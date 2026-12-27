# ONNX Runtime 1.23.2

The headers in `include/` are the unmodified C and C++ API headers from
`https://github.com/microsoft/onnxruntime/tree/v1.23.2/include/onnxruntime/core/session`.
`LICENSE` is the corresponding upstream MIT license.

`lib/aarch64/libonnxruntime.so.1.23.2` is copied byte-for-byte from the
installed `onnxruntime==1.23.2` Linux aarch64 wheel used by the existing
Python WBC. Its SHA-256 is
`ab8c4363e06ac80b3d1279ea55ebea44e906c5b131ba783ff684a067540c0e94`.
The CMake build checks this hash. The C++ WBC links to this native library
directly and does not import Python or its ONNX bindings.
