import serial, time, sys
s = serial.Serial("COM4", 115200, timeout=0.5)
time.sleep(0.5); s.read(65536)
s.write((sys.argv[1] + "\r\n").encode()); s.flush()
t0 = time.time(); buf = b""
while time.time() - t0 < float(sys.argv[2] if len(sys.argv) > 2 else 40):
    buf += s.read(4096)
    if b"\n> " in buf[-200:] and time.time() - t0 > 3: break
print(buf.decode("utf-8", "replace").encode("ascii", "replace").decode()[-1500:])
