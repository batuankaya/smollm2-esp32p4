import serial, time, sys
s = serial.Serial("COM4", 115200, timeout=0.5)
s.setDTR(False); s.setRTS(True); time.sleep(0.1); s.setRTS(False)
t0 = time.time(); buf = b""
while time.time() - t0 < float(sys.argv[1] if len(sys.argv) > 1 else 40):
    buf += s.read(4096)
txt = buf.decode("utf-8", "replace").encode("ascii", "replace").decode()
for l in txt.splitlines():
    if any(k in l.lower() for k in ["wifi", "ulke", " ap ", "tarama", "ip", "baglan", "hedef", "sebep"]):
        print(l[:200])
