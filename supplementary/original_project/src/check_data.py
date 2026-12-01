from pathlib import Path

import numpy as np


DATA_PATH = Path(
    "/home/cy/test/Forward_RTM/forward_output_D17_1_model/"
    "1source_seismogram.bin"
)
N_TRACES = 501
N_SAMPLES = 20_000


def main() -> None:
    expected_bytes = N_TRACES * N_SAMPLES * np.dtype("<f4").itemsize
    actual_bytes = DATA_PATH.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"文件大小不匹配: 实际 {actual_bytes} 字节，"
            f"预期 {expected_bytes} 字节"
        )

    record = np.memmap(
        DATA_PATH,
        dtype="<f4",
        mode="r",
        shape=(N_TRACES, N_SAMPLES),
    )

    rms = float(np.sqrt(np.mean(np.square(record))))
    print(f"文件: {DATA_PATH}")
    print(f"shape: {record.shape}")
    print(f"dtype: {record.dtype}")
    print(f"最小值: {float(record.min()):.8g}")
    print(f"最大值: {float(record.max()):.8g}")
    print(f"均值: {float(record.mean()):.8g}")
    print(f"RMS: {rms:.8g}")
    print("读取检查成功：原始文件以只读方式打开。")


if __name__ == "__main__":
    main()
