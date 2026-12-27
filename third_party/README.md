# Third-party dependencies

Humaniom includes the [G1 deployment subset of LogosDeploy v1.3](logosdeploy/) from revision `754692f6232b16554af2e6567c9b1a097ee0e424`. The ROS interface package uses the same generic maintainer contact as the WBC package. Both a normal clone and a source archive contain the same files. No separate controller repository or Git credentials are needed.

## Check the G1 controller source

From the project root on each machine, check the source offline.

```bash
python -m tools.dev.g1_wbc_assets
```

Expect `verified: ["logos_v1_3"]` and `models: false`. The [manifest](../configs/inference/humanoid/wbc_contracts/logos_v1_3.json) records the original revision and SHA-256 of each bundled file. Packaging, native builds and Python loading use the [same verifier](../humaniom/serve/wbc/g1_wbc_common.py). Keep generated files outside `logosdeploy/src/`.

Run `python -m tools.dev.g1_wbc_assets --include-models` to verify the bundled Sparse and Velocity controllers as well. Both ONNX files are ordinary Git blobs. The [G1 guide](../doc/real_world/unitree_g1.md#run-the-g1-body-in-mujoco) covers the native build and offline body simulation. The snapshot omits upstream recording, teleoperation, web and other robot applications.

### Included components and notices

- The Sparse D 10k and Velocity policies are separate from the three-view Humaniom policy. The [Sparse provenance summary](../work_dirs/logos_releases/v1_3/checkpoints/wbc-releases/20261108/sparse_d_10k/provenance.json) records the original export hash. The packaged ONNX omits exporter stack traces containing local paths. Use the manifest for the packaged digests. Controller weights retain their respective terms.

- The [WBC](logosdeploy/src/wbc/package.xml), [common C++ code](logosdeploy/src/common/package.xml) and [ROS message definitions](logosdeploy/src/interfaces/package.xml) retain their upstream license declarations. Build the two Humaniom adapters with the [project CMake file](../humaniom/serve/wbc/logos_native/CMakeLists.txt).
- [ONNX Runtime 1.23.2](logosdeploy/src/common/vendor/onnxruntime/SOURCE.md) includes the headers and Linux aarch64 library under its [MIT license](logosdeploy/src/common/vendor/onnxruntime/LICENSE).
- The bundled [Unitree SDK2 Python transport](logosdeploy/src/wbc/python/unitree_sdk2py/) comes from `EGalahad/unitree_sdk2_python` revision `df04a6b1924f913a45186d77ebf89d7d2a8102af` and retains its [BSD-3-Clause license](logosdeploy/src/wbc/vendor/licenses/LICENSE.unitree-sdk2py).
- The [G1 body](logosdeploy/src/description/models/g1/SOURCE.md) and [Revo2](logosdeploy/src/wbc/python/sim2real/hands/assets/SOURCE.md) models retain their [body](logosdeploy/src/description/models/g1/LICENSE) and [hand](logosdeploy/src/wbc/python/sim2real/hands/assets/LICENSE) licenses. The upstream provenance notes also describe files outside this subset. Use the manifest for the exact inventory.

## Simulation

See the [SIMPLE guide](../doc/benchmarks/simple.md#install-simple) for the separate simulator checkout and controller requirements.
