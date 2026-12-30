
from pathlib import Path
import zipfile

ZIP_PATH = Path(
    r"D:\ACL 2027\databackup\1"
    r"\codeeval_MI_recommended_ALL_RUNS_20261228T170652.zip"
)

if not ZIP_PATH.is_file():
    raise FileNotFoundError(ZIP_PATH)

size = ZIP_PATH.stat().st_size

print("=" * 70)
print("ZIP DIAGNOSTICS")
print("=" * 70)

print("Filename:", ZIP_PATH.name)
print("Size in bytes:", size)
print("Size in MB:", round(size / 1024**2, 3))
print("Size in GB:", round(size / 1024**3, 3))

with ZIP_PATH.open("rb") as f:

    header = f.read(16)

    f.seek(max(0, size - 65557))
    tail = f.read()

print("\nFirst 16 bytes:", header.hex(" "))

print("ZIP local header:", header.startswith(b"PK\x03\x04"))

print(
    "ZIP central directory end:",
    b"PK\x05\x06" in tail
)

print(
    "ZIP64 central directory end:",
    b"PK\x06\x06" in tail
)

print("Recognized as ZIP:", zipfile.is_zipfile(ZIP_PATH))

print("\n" + "=" * 70)

if size == 0:
    print("ERROR: The archive is empty.")

elif header.startswith(b"PK\x03\x04") and \
        b"PK\x05\x06" not in tail:

    print("ERROR: ZIP archive appears incomplete or damaged.")
    print("The central directory end record is missing.")

elif not zipfile.is_zipfile(ZIP_PATH):

    print("ERROR: Invalid or corrupted ZIP structure.")

else:
    print("ZIP structure recognized.")
