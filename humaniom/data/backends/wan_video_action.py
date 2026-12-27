from __future__ import annotations

import torch

from humaniom.data.action.normalization import maybe_build_or_load_global_norm
from humaniom.contracts.action import get_action_layout
from humaniom.data.backends.wan_base import WanDatasetBase, WanVideoClipMixin
from humaniom.data.state.input import (
    build_state_tensors,
    state_for_action_layout,
    load_state_norm,
    normalize_state_anchor,
    parse_bool,
    state_input_keys_from_config,
)
from humaniom.data.text.embeddings import build_text_embedding_store
from humaniom.data.video_action.action_chunks import (
    build_action_tensors,
    split_action_item,
)
from humaniom.data.video_action.action_duration import WanVideoActionDurationMixin
from humaniom.data.video_action.clip_assembly import (
    build_joint_video_item as _build_joint_video_item_helper,
    ordered_video_specs as _ordered_video_specs_helper,
    query_union_video_frames as _query_union_video_frames_helper,
)
from humaniom.data.video_action.data_module import build_supervised_data_module
from humaniom.data.video_action.dataset_builders import (
    dataset_mlp_name_from_config as _dataset_mlp_name_from_config,
    random_subset as _random_subset,
)
from humaniom.data.video_action.text_features import extract_text_embedding
from humaniom.contracts.video_action import canonicalize_video_frame_semantics
from humaniom.data.collator import VideoActionDataCollator
from humaniom.data.config import VideoActionDataConfig
from humaniom.data.vision.errors import VideoDecodeSampleError
from humaniom.data.sources.lerobot.plugins.decode_pressure import (
    is_decode_timeout_exception,
    is_decord_pressure_exception,
)


class WanVideoActionDataset(WanVideoActionDurationMixin, WanVideoClipMixin, WanDatasetBase):
    """Wan video-action dataset for joint video+action flow matching training.

    Loads LeRobot data, builds video tensors (with multiview support),
    splits into history/future segments, and prepares action tensors.
    """

    def __init__(self, args: VideoActionDataConfig, split: str | None = None):
        super().__init__(
            args=args,
            split=split,
            action_layout_name=args.action_layout,
            action_dim=args.max_action_dim,
            add_joint_in_action=args.add_joint_in_action,
            target_action_fps=args.target_action_fps,
        )
        self.action_layout = get_action_layout(args.action_layout)
        if int(args.max_action_dim) < int(self.action_layout.dim):
            raise ValueError(
                f"max_action_dim must be >= action_layout dim; got max_action_dim={args.max_action_dim}, "
                f"layout={self.action_layout.name}, layout_dim={int(self.action_layout.dim)}"
            )
        # --- video config ---
        self.video_size = (int(args.video_height), int(args.video_width))
        self.reasoner_image_config = args.reasoner_image_config
        self._init_camera_and_size_controls()
        self.text_embed_dim = int(args.text_embed_dim)
        self.video_num_frames = int(args.video_num_frames or 21)
        self.target_video_fps = float(args.video_fps or 10.0)
        self.target_action_fps = float(args.target_action_fps or 30.0)
        self.shuffle_multiview_order = bool(args.shuffle_multiview_order)
        self.multiview_layout = str(args.multiview_layout or "time")
        self.is_train_split = split is None or str(split).lower().strip() == "train"
        # --- text embedding config ---
        self.use_precomputed_text_embeddings = bool(args.use_precomputed_text_embeddings)
        self.require_text_embeddings = bool(args.require_text_embeddings)
        self.fallback_text_prompt = str(args.fallback_text_prompt or "").strip()
        self.text_embedding_cache_path = (
            list(args.text_embedding_cache_paths)
            if args.text_embedding_cache_paths
            else args.text_embedding_cache_path
        )
        self.text_embedding_cache_format = str(args.text_embedding_cache_format or "auto")
        self.text_embedding_indexed_lru_size = int(args.text_embedding_indexed_lru_size or 1024)
        self.text_embedding_store = build_text_embedding_store(
            self.text_embedding_cache_path,
            cache_format=self.text_embedding_cache_format,
            indexed_lru_size=self.text_embedding_indexed_lru_size,
        )
        # --- history/future split config ---
        self.future_video_num_frames = int(args.future_video_num_frames)
        self.current_observation_only_video_decode = False
        self.history_action_steps = int(args.history_action_steps)
        self.future_action_steps = int(args.future_action_steps)
        self.state_input_enabled = parse_bool(args.state_input_enabled)
        self.max_state_dim = int(args.max_state_dim or 128)
        self.state_horizon = int(args.state_horizon or 1)
        if self.state_horizon != 1:
            raise ValueError("state_horizon > 1 is not supported yet.")
        self.state_anchor = normalize_state_anchor(args.state_anchor)
        self.require_state_input = parse_bool(args.require_state_input)
        self.state_norm = load_state_norm(args.state_norm_path) if self.state_input_enabled else None
        semantics = canonicalize_video_frame_semantics(args)
        self.current_video_num_frames = int(semantics["current_video_num_frames"])
        self.sparse_history_video_num_frames = int(semantics["sparse_history_video_num_frames"])
        # --- sparse-history config ---
        self.sparse_history_fps = float(args.sparse_history_fps or 1.0)
        self.sparse_history_simulate_short_history_prob = float(
            args.sparse_history_simulate_short_history_prob or 0.0
        )
        self.strict_source_local_retry = bool(
            args._strict_source_local_retry
        )
        self.defer_transient_decode_retry_to_parent = bool(
            args._defer_transient_decode_retry_to_parent
        )
        self._validate_action_configuration()
        # --- action sampling: align future-action duration with future-video duration ---
        self._resize_leaf_chunk_sizes_for_action_duration()

    _load_data_configs = staticmethod(WanDatasetBase._load_data_configs)

    def enable_current_observation_only_video_decode(self) -> None:
        """Use current images and let the action config own its horizon."""

        self.current_observation_only_video_decode = True
        # Recompute in case a consumer selects this mode after construction.
        self._resize_leaf_chunk_sizes_for_action_duration()

    def _state_input_keys_for_index(self, index: int) -> list[str]:
        try:
            _, leaf = self._get_lerobot_dataset_and_leaf(index)
            cfg = getattr(leaf, "config", None)
            return state_input_keys_from_config(cfg)
        except Exception:
            return []

    def _state_required_for_index(self, index: int) -> bool:
        if self.require_state_input:
            return True
        try:
            _, leaf = self._get_lerobot_dataset_and_leaf(index)
            return parse_bool(getattr(getattr(leaf, "config", None), "require_state_input", False))
        except Exception:
            return False

    def _build_state_item(self, item: dict, index: int | None = None) -> dict:
        if not self.state_input_enabled:
            return build_state_tensors(
                item,
                state_input_keys=[],
                max_state_dim=self.max_state_dim,
                state_horizon=self.state_horizon,
                state_anchor=self.state_anchor,
                state_norm=None,
                require_state=False,
            )
        keys = self._state_input_keys_for_index(int(index)) if index is not None else []
        if item.get("_canonical_state") is not None:
            keys = ["_canonical_state"]
            item = {**item, "_canonical_state": state_for_action_layout(item["_canonical_state"], self.action_layout.name)}
        require_state = self._state_required_for_index(int(index)) if index is not None else self.require_state_input
        return build_state_tensors(
            item,
            state_input_keys=keys,
            max_state_dim=self.max_state_dim,
            state_horizon=self.state_horizon,
            state_anchor=self.state_anchor,
            state_norm=self.state_norm,
            require_state=require_state,
        )

    def __len__(self):
        return len(self.lerobot_dataset)

    # ------------------------------------------------------------------
    # Text embedding helpers
    # ------------------------------------------------------------------

    def _extract_text_emb(self, item: dict) -> torch.Tensor:
        return extract_text_embedding(
            item,
            text_embedding_store=self.text_embedding_store,
            use_precomputed_text_embeddings=self.use_precomputed_text_embeddings,
            require_text_embeddings=self.require_text_embeddings,
            fallback_text_prompt=self.fallback_text_prompt,
            text_embed_dim=self.text_embed_dim,
            text_embedding_cache_path=self.text_embedding_cache_path,
        )

    # ------------------------------------------------------------------
    # Action tensor helpers
    # ------------------------------------------------------------------

    def _build_action_tensors(
        self,
        item: dict,
        future_action_source_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return build_action_tensors(
            item,
            future_action_source_steps=future_action_source_steps,
            history_action_steps=self.history_action_steps,
            future_action_steps=self.future_action_steps,
            action_layout=self.action_layout,
            max_action_dim=int(self.args.max_action_dim),
            chunk_size=int(self.args.chunk_size),
            uniform_sample_indices_fn=self._uniform_sample_indices,
        )

    def _split_action_item(
        self,
        actions: torch.Tensor,
        action_is_pad: torch.Tensor,
        action_dim_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return split_action_item(
            actions=actions,
            action_is_pad=action_is_pad,
            action_dim_mask=action_dim_mask,
            history_action_steps=self.history_action_steps,
            future_action_steps=self.future_action_steps,
        )

    # ------------------------------------------------------------------
    # Sparse history video sampling
    # ------------------------------------------------------------------

    def _resolve_history_episode_indices(
        self,
        item: dict,
        leaf_ds,
        *,
        num_frames: int,
        stride: int,
    ) -> tuple[int, list[int], list[bool]]:
        cur_base_idx = self._to_int_meta(item.get("base_index", None))
        if cur_base_idx is None:
            raise ValueError("LeRobot sample is missing base_index; cannot build sparse history clip.")

        cur_episode = self._to_int_meta(item.get("episode_index", None))
        if cur_episode is None:
            cur_episode = self._get_episode_id_at_index(leaf_ds, cur_base_idx)
        if cur_episode is None:
            raise ValueError("LeRobot sample is missing episode_index; cannot build sparse history clip.")

        # DreamZero-style causal cache should only see strict past observations.
        # Exclude `base_index` itself, since that frame is already used as the
        # explicit conditional frame for the current prediction block.
        candidate_indices = [
            int(cur_base_idx - (int(num_frames) - step) * stride)
            for step in range(int(num_frames))
        ]
        max_index = len(leaf_ds.hf_dataset)
        fetch_positions: list[int] = []
        fetch_indices: list[int] = []
        for pos, target_idx in enumerate(candidate_indices):
            if 0 <= int(target_idx) < int(max_index):
                fetch_positions.append(pos)
                fetch_indices.append(int(target_idx))

        fetched_episode_ids: dict[int, int | None] = {}
        if fetch_indices:
            values = self._get_hf_column_values(leaf_ds, fetch_indices, "episode_index")
            for pos, value in zip(fetch_positions, values, strict=False):
                fetched_episode_ids[pos] = self._to_int_meta(value)

        valid_indices: list[int] = []
        valid_mask: list[bool] = []
        for pos, target_idx in enumerate(candidate_indices):
            same_episode = fetched_episode_ids.get(pos, None) == cur_episode
            is_valid = bool(same_episode and 0 <= int(target_idx) < int(max_index))
            valid_mask.append(is_valid)
            if is_valid:
                valid_indices.append(int(target_idx))

        earliest_valid_idx = int(valid_indices[0]) if valid_indices else int(cur_base_idx)
        effective_indices = [int(target_idx) if is_valid else earliest_valid_idx for target_idx, is_valid in zip(candidate_indices, valid_mask, strict=False)]
        frame_is_pad = [not is_valid for is_valid in valid_mask]
        return int(cur_episode), effective_indices, frame_is_pad

    def _maybe_simulate_short_sparse_history(
        self,
        effective_indices: list[int],
        frame_is_pad: list[bool],
    ) -> tuple[list[int], list[bool]]:
        if not self.is_train_split:
            return effective_indices, frame_is_pad
        if float(self.sparse_history_simulate_short_history_prob) <= 0.0:
            return effective_indices, frame_is_pad
        if torch.rand(1).item() >= float(self.sparse_history_simulate_short_history_prob):
            return effective_indices, frame_is_pad
        if not effective_indices:
            return effective_indices, frame_is_pad

        valid_positions = [idx for idx, is_pad in enumerate(frame_is_pad) if not bool(is_pad)]
        if not valid_positions:
            return effective_indices, frame_is_pad

        keep_from_offset = int(torch.randint(0, len(valid_positions), (1,)).item())
        keep_from = int(valid_positions[keep_from_offset])
        earliest_kept = int(effective_indices[keep_from])
        sim_indices = list(effective_indices)
        sim_pad = list(frame_is_pad)
        for idx in range(keep_from):
            sim_indices[idx] = earliest_kept
            sim_pad[idx] = True
        return sim_indices, sim_pad

    def _ordered_video_specs(
        self,
        video_keys: list[str],
        *,
        source_yaml: str | None = None,
        leaf_ds=None,
        episode_index: int | None = None,
    ) -> tuple[str, list[tuple[str, int]]]:
        return _ordered_video_specs_helper(
            self,
            video_keys,
            source_yaml=source_yaml,
            leaf_ds=leaf_ds,
            episode_index=episode_index,
        )

    def _query_union_video_frames(
        self,
        *,
        leaf_ds,
        episode_index: int,
        video_keys: list[str],
        union_effective_indices: list[int],
    ) -> dict[str, torch.Tensor]:
        return _query_union_video_frames_helper(
            self,
            leaf_ds=leaf_ds,
            episode_index=episode_index,
            video_keys=video_keys,
            union_effective_indices=union_effective_indices,
        )

    def _build_joint_video_item(
        self,
        item: dict,
        i: int,
        *,
        video_keys: list[str],
    ) -> dict[str, torch.Tensor]:
        return _build_joint_video_item_helper(
            self,
            item,
            i,
            video_keys=video_keys,
        )

    # ------------------------------------------------------------------
    # Core data loading
    # ------------------------------------------------------------------

    def _get_lerobot_video_action_item(self, i: int) -> dict:
        if hasattr(self.lerobot_dataset, "get_item_without_video"):
            try:
                item = self.lerobot_dataset.get_item_without_video(i, include_actions=True)
            except TypeError as exc:
                if "include_actions" not in str(exc):
                    raise
                item = self.lerobot_dataset.get_item_without_video(i)
        else:
            item = self.lerobot_dataset[i]
        video_keys = self._collect_video_keys(item, i)
        joint_video = self._build_joint_video_item(item, i, video_keys=video_keys)

        # Video-action follows future-video duration; current-image VLA follows
        # its explicit action FPS and step count.
        base_ds, leaf_ds = self._get_lerobot_dataset_and_leaf(i)
        future_action_source_steps = self._compute_future_action_source_steps(leaf_ds)
        action_duration_seconds = self._compute_action_supervision_duration_seconds(leaf_ds)

        actions, action_is_pad, action_dim_mask, component_mask = self._build_action_tensors(
            item,
            future_action_source_steps=future_action_source_steps,
        )

        split_actions = self._split_action_item(
            actions=actions,
            action_is_pad=action_is_pad,
            action_dim_mask=action_dim_mask,
        )
        state_item = self._build_state_item(item, index=i)
        out = {
            "action_fps": torch.tensor(
                [
                    float(min(int(self.future_action_steps), int(future_action_source_steps)))
                    / max(float(action_duration_seconds), 1e-6)
                ],
                dtype=torch.float32,
            ),
            "future_actions": split_actions["future_actions"].unsqueeze(0),
            "future_action_is_pad": split_actions["future_action_is_pad"].unsqueeze(0),
            "action_dim_mask": split_actions["action_dim_mask"].unsqueeze(0),
            "state": state_item["state"],
            "state_dim_mask": state_item["state_dim_mask"],
            "state_token_mask": state_item["state_token_mask"],
            "has_state": state_item["has_state"],
            "task": item.get("task", ""),
            "robot_name": (
                getattr(base_ds, "robot_embedding_name", None) or item.get("robot_name")
            ),
            "repo_id": item.get("repo_id", None),
            "dataset_mlp_name": item.get(
                "dataset_mlp_name",
                _dataset_mlp_name_from_config(getattr(leaf_ds, "config", None)),
            ),
            "action_format": item.get("action_format", None),
            "source_yaml": getattr(leaf_ds, "_source_yaml", None),
        }
        # Raw source identity is metadata for optional paired annotation readers.
        out.update(current_video=joint_video['current_video'],
            current_view_indices=joint_video['current_view_indices'],
            current_video_is_pad=joint_video['current_video_is_pad'],
            history_actions=split_actions['history_actions'].unsqueeze(0),
            history_action_is_pad=split_actions['history_action_is_pad'].unsqueeze(0),
            text_emb=self._extract_text_emb(item).unsqueeze(0))
        if component_mask is not None:
            if self.history_action_steps:
                raise ValueError("Action component masks currently require zero history steps")
            out["future_action_component_mask"] = component_mask[:self.future_action_steps].unsqueeze(0)
        if not self.current_observation_only_video_decode:
            out.update(
                {
                    "sparse_history_video": joint_video["sparse_history_video"],
                    "sparse_history_view_indices": joint_video["sparse_history_view_indices"],
                    "sparse_history_video_is_pad": joint_video["sparse_history_video_is_pad"],
                    "future_video": joint_video["future_video"],
                    "future_view_indices": joint_video["future_view_indices"],
                    "future_video_is_pad": joint_video["future_video_is_pad"],
                    "future_video_loss_mask": joint_video["future_video_loss_mask"],
                    "video_fps": joint_video["video_fps"],
                    "_main_effective_indices": joint_video["_main_effective_indices"],
                    "_main_frame_is_pad": joint_video["_main_frame_is_pad"],
                    "_sparse_history_effective_indices": joint_video["_sparse_history_effective_indices"],
                    "_sparse_history_frame_is_pad": joint_video["_sparse_history_frame_is_pad"],
                }
            )
        for key in (
            "_reasoner_current_images",
            "_image_geometry",
        ):
            if key in joint_video:
                out[key] = joint_video[key]
        return out

    def get_action_only(self, i: int):
        return self.lerobot_dataset.get_action_only(int(i))

    def get_action_only_with_meta(self, i: int):
        if hasattr(self.lerobot_dataset, "get_action_only_with_meta"):
            return self.lerobot_dataset.get_action_only_with_meta(int(i))
        return self.lerobot_dataset.get_action_only(int(i))

    def _repo_id_for_retry_index(self, i: int) -> str | None:
        try:
            if hasattr(self.lerobot_dataset, "get_repo_id_for_index"):
                repo_id = self.lerobot_dataset.get_repo_id_for_index(int(i))
            else:
                _, leaf_ds = self._get_lerobot_dataset_and_leaf(int(i))
                repo_id = getattr(leaf_ds, "repo_id", None)
        except Exception:
            return None
        if repo_id is None:
            return None
        repo_id = str(repo_id).strip()
        return repo_id or None

    def _retry_lerobot_index_same_repo(self, i: int, *, tries: int = 64) -> int:
        """Keep decode-error retries inside the original repo bucket.

        Repo-homogeneous batches may intentionally mix sources with different
        view counts/resolutions across batches, but not within one batch. A
        global retry after a bad video can break that invariant.
        """
        direct_sampler = getattr(self.lerobot_dataset, "sample_index_same_source", None)
        if callable(direct_sampler):
            try:
                return int(direct_sampler(int(i)))
            except Exception:
                pass

        try:
            base_dataset, _ = self._get_lerobot_dataset_and_leaf(int(i))
        except Exception:
            return int(i)
        total = int(len(self.lerobot_dataset))
        for _ in range(max(1, int(tries))):
            candidate = int(torch.randint(0, max(total, 1), (1,)).item())
            try:
                candidate_base, _ = self._get_lerobot_dataset_and_leaf(candidate)
            except Exception:
                continue
            if candidate_base is base_dataset:
                return candidate
        return int(i)

    def _strict_sample_errors_for_index(self, i: int) -> bool:
        try:
            _, leaf = self._get_lerobot_dataset_and_leaf(int(i))
        except Exception:
            return False
        return bool(getattr(leaf, "strict_sample_errors", False))

    def __getitem__(self, i: int):
        max_try = 5
        last_err = None
        original_i = int(i)
        for _ in range(max_try):
            try:
                return self._get_lerobot_video_action_item(i)
            except Exception as exc:
                if getattr(exc, "fatal_data_integrity", False):
                    raise
                if self.defer_transient_decode_retry_to_parent and isinstance(exc, VideoDecodeSampleError):
                    raise
                if self._strict_sample_errors_for_index(original_i):
                    raise
                if isinstance(exc, ValueError) and "Offline text embedding is required but missing" in str(exc):
                    raise
                last_err = exc
                if self.defer_transient_decode_retry_to_parent and (
                    is_decode_timeout_exception(exc) or is_decord_pressure_exception(exc)
                ):
                    raise
                if self.strict_source_local_retry:
                    i = self._retry_lerobot_index_same_repo(int(i))
                else:
                    i = int(torch.randint(0, max(int(len(self.lerobot_dataset)), 1), (1,)).item())
        repo_id = self._repo_id_for_retry_index(original_i)
        print(
            "[WanVideoActionDataset][retry_exhausted] "
            f"strict_source_local={self.strict_source_local_retry} initial_index={original_i} "
            f"last_index={int(i)} repo_id={repo_id} "
            f"last_error={type(last_err).__name__ if last_err is not None else 'Unknown'}: {last_err}",
            flush=True,
        )
        raise RuntimeError("[WanVideoActionDataset][Fatal] Failed after retries") from last_err


def make_supervised_data_module(
    *,
    args: VideoActionDataConfig,
    include_eval: bool = True,
    build_norm: bool = True,
):
    return build_supervised_data_module(
        args=args,
        dataset_cls=WanVideoActionDataset,
        collator_cls=VideoActionDataCollator,
        random_subset_fn=_random_subset,
        norm_builder=maybe_build_or_load_global_norm,
        include_eval=include_eval,
        build_norm=build_norm,
    )
