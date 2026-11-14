"""Optional TensorFlow 2.10 GPU detection; no torch dependency."""
def device_info(backend: str = "auto") -> dict:
    result = {"requested": backend, "selected": "cpu", "cuda_available": False,
              "gpu_name": None, "tensorflow_version": None}
    if backend == "cpu":
        return result
    if backend not in ("auto", "tensorflow", "cpu"):
        raise ValueError("backend must be auto, cpu, or tensorflow")
    try:
        import tensorflow as tf
        result["tensorflow_version"] = tf.__version__
        gpus = tf.config.list_physical_devices("GPU")
        result["cuda_available"] = bool(gpus)
        if gpus:
            result["selected"] = "tensorflow"
            details = tf.config.experimental.get_device_details(gpus[0])
            result["gpu_name"] = details.get("device_name", gpus[0].name)
    except ImportError:
        if backend == "tensorflow":
            raise RuntimeError("TensorFlow not installed")
    if backend == "tensorflow" and not result["cuda_available"]:
        raise RuntimeError("TensorFlow GPU requested but not available")
    return result
