"""Điểm chạy nhanh không cần cài đặt: python main.py <lệnh> ... (tương đương python -m huffimg)."""
from huffimg.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
