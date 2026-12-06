import subprocess
p = subprocess.Popen(
    ["docker", "exec", "-i", "shiadata-graph-vasael-o-shia-1", "python", "-m", "src.mcp.hadith_phase1_server"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)
req = '{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "1.0"}}}\n'
out, err = p.communicate(req.encode('utf-8'), timeout=5)
print("STDOUT:", out.decode('utf-8', errors='ignore'))
print("STDERR:", err.decode('utf-8', errors='ignore'))
