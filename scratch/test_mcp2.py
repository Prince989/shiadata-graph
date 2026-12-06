import subprocess, json
p = subprocess.Popen(
    ["docker", "exec", "-i", "shiadata-graph-vasael-o-shia-1", "python", "-m", "src.mcp.hadith_phase1_server"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)
req = '{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}}\n'
p.stdin.write(req.encode('utf-8'))
p.stdin.flush()
line = p.stdout.readline()
print("STDOUT:", line.decode('utf-8', errors='ignore'))
p.kill()
