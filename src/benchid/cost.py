def usd_from_gpu_seconds(seconds: float, usd_per_hour: float) -> float:
    return seconds * usd_per_hour / 3600
