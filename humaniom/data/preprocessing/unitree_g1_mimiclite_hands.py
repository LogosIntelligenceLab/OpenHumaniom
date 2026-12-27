"""Validate prepared G1 body and hand references against both parents."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from humaniom.contracts.unitree_g1_pose import HANDS_LAYOUT, contract
from humaniom.contracts.unitree_g1_joints import REVO2_JOINT_NAMES
from humaniom.data.preprocessing.unitree_g1_recordings import inventory, inventory_entries, read_json


ENCODER_SHA256 = "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3"
DECODER_SHA256 = "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed"
OBSERVATION_SHA256 = "466d05947c78af6c76388adfb86e3a2a77b2a1d921a64883ed3d085ebf58de1b"
FORMAT = "unitree_g1_mimiclite_hands_v1"
REVIEWS = {"meta/mimiclite_labels.json", "meta/mimiclite_validation.json"}


def joined_targets(body, hand, segment):
    """Join by original episode and exact frame interval; never by rounded time."""
    first, last = segment["source_start_frame"], segment["source_end_frame_exclusive"]
    selected = hand.slice(first, last-first)
    source = int(segment["source_episode_index"])
    if len(selected) != len(body) or len(body) != last-first:
        raise ValueError("Body/hand source intervals differ")
    for key, expected in (("episode_index", np.full(len(body), source)),
                          ("frame_index", np.arange(first,last))):
        if not np.array_equal(np.asarray(selected[key]), expected):
            raise ValueError("Hand source episode/frame identity differs")
        if not np.array_equal(np.asarray(body["source."+key]), expected):
            raise ValueError("Body source episode/frame identity differs")
    for key in ("human_motion.hand_metadata", "observation.hand_metadata"):
        if key in body.column_names and (key not in selected.column_names or not body[key].equals(selected[key])):
            raise ValueError("Body/hand validity or int64 timestamps differ")
    if "source.action" in selected.column_names and not body["source.action"].equals(selected["source.action"]):
        raise ValueError("Recorded robot reference differs between WBC views")
    targets = np.asarray(selected["action"].to_pylist(), np.float32)
    validity = np.asarray(selected["action.valid"].to_pylist(), np.float32)
    poses = np.asarray(body["action"].to_pylist(), np.float32)
    body_valid = np.asarray(body["action.valid"].to_pylist(), np.float32)
    if (targets.shape != (len(body),76) or validity.shape != targets.shape
            or poses.shape != (len(body),36) or body_valid.shape != poses.shape
            or not np.isfinite(targets).all() or not np.isfinite(poses).all()
            or not np.all(body_valid == 1) or not np.all((validity == 0) | (validity == 1))):
        raise ValueError("Invalid physical body/hand target shape or validity")
    return np.c_[poses,targets[:,64:]], np.c_[body_valid,validity[:,64:]]


def _parents(body_root, hand_root):
    body, hand = (read_json(p/'meta/mimiclite_labels.json') if i == 0 else
                  read_json(p/'meta/sonic_labels.json') for i,p in enumerate((body_root,hand_root)))
    if (Path(body["source"]).resolve() != Path(hand["source"]).resolve()
            or body["contract"] != contract() or hand["contract"]["action_dim"] != 76):
        raise ValueError("WBC parents must share the same immutable native source")
    expected = {"layout":"unitree_g1_sonic64_revo2_12", "hand_joint_names":list(REVO2_JOINT_NAMES),
                "encoder_sha256":ENCODER_SHA256, "decoder_sha256":DECODER_SHA256,
                "observation_config_sha256":OBSERVATION_SHA256}
    if any(hand["contract"].get(key) != value for key,value in expected.items()):
        raise ValueError("Hand source joint order or frozen SONIC contract differs")
    body_fp = body.get("retarget_provider",{}).get("sha256")
    hand_fp = hand["contract"].get("retarget_fingerprint")
    if body_fp is not None and body_fp != hand_fp:
        raise ValueError("Body and fingers were produced by different retarget providers")
    return body, hand


def audit_mimiclite_hands(root):
    """Recheck parent inventories and every numeric join, including component masks."""
    root=Path(root);labels=read_json(root/'meta/mimiclite_labels.json')
    if labels['labels_format'] != FORMAT or labels['contract'] != contract(HANDS_LAYOUT):
        raise ValueError('Unknown Mimic Lite hands contract')
    body_root,hand_root=Path(labels['body_source']),Path(labels['hand_source'])
    body,_=_parents(body_root,hand_root)
    if labels['segments'] != body['segments'] or labels['body_labels_format'] != body['labels_format']:
        raise ValueError('Hands view changed a body segment or recording identity')
    parents={'body':inventory(body_root),'hand':inventory(hand_root)}
    if parents != {k: inventory_entries(v) for k, v in labels['parent_inventory'].items()}:
        raise ValueError('Audited body or hand parent changed')
    prepared=[record for record in inventory(root) if record['path'] not in REVIEWS]
    if prepared != inventory_entries(labels['prepared_inventory']):
        raise ValueError('Hands prepared data or media changed')
    info,body_info,hand_info=(read_json(p/'meta/info.json') for p in (root,body_root,hand_root))
    count=0
    for segment in labels['segments']:
        index,source=segment['episode_index'],segment['source_episode_index']
        rel=info['data_path'].format(episode_index=index,episode_chunk=index//info['chunks_size'])
        body_rel=body_info['data_path'].format(episode_index=index,episode_chunk=index//body_info['chunks_size'])
        hand_rel=hand_info['data_path'].format(episode_index=source,episode_chunk=source//hand_info['chunks_size'])
        old,table=pq.read_table(body_root/body_rel),pq.read_table(root/rel)
        targets,valid=joined_targets(old,pq.read_table(hand_root/hand_rel),segment)
        for key in old.column_names:
            if key not in ('action','action.valid') and not old[key].equals(table[key]):
                raise ValueError('Hands view changed a preserved field: '+key)
        for key,expected in (('action',targets),('action.valid',valid)):
            if not np.array_equal(np.asarray(table[key].to_pylist()),expected):
                raise ValueError('Hands target or validity differs from exact source join')
        count+=len(table)
    if count != labels['frames'] or count != info['total_frames']:
        raise ValueError('Hands source coverage differs')
    return {'schema':'unitree_g1_mimiclite_validation_v1','integrity_status':'passed',
            'training_qualification':'not_qualified','frames':count,'episodes':len(labels['segments']),
            'findings':labels['body_integrity_review']['findings'],
            'not_verified':['physical_grasp_success','closed_loop_tracking','physical_robot_execution'],
            'checks':['audited_body_parent_inventory','hand_parent_inventory',
                      'complete_source_fields_exact','original_episode_frame_hand_join',
                      'source_hand_validity_and_int64_timestamps','unchanged_segment_and_media_contract']}
