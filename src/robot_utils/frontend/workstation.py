"""Local process ownership for fixed, non-actuating workstation nodes."""

import asyncio
import os
import sys
from contextlib import asynccontextmanager

import httpx

MODULES = {
    "lidar_obstacles": "robot_utils.nodes.lidar_obstacles",
    "lidar": "robot_utils.nodes.lidar",
    "lidar_slam": "robot_utils.nodes.lidar_slam",
}


@asynccontextmanager
async def managed_service(name, port, proxy_port, root):
    args = [sys.executable, "-m", "robot_utils.frontend.workstation", name, "--port", str(port)]
    env = os.environ.copy()
    if name == "lidar_slam":
        args.extend(["--proxy", f"http://127.0.0.1:{proxy_port}", "--root", str(root)])
        deps = root / "slam-deps"
        if deps.is_dir():
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [env.get("PYTHONPATH"), str(deps)]))
    elif name == "lidar_obstacles":
        args.extend(["--proxy", f"http://127.0.0.1:{proxy_port}"])
    elif name != "lidar":
        raise ValueError("Unknown workstation service")
    # Do not adopt an independently running listener or send it a shutdown signal.
    try:
        _, writer = await asyncio.open_connection("127.0.0.1", port)
    except ConnectionRefusedError:
        pass
    else:
        writer.close()
        await writer.wait_closed()
        raise RuntimeError(f"{name} port {port} is occupied. Stop the standalone process or disable managed mode.")
    child = await asyncio.create_subprocess_exec(*args, env=env, stdin=asyncio.subprocess.PIPE, start_new_session=True)
    try:
        async with httpx.AsyncClient(timeout=0.4, trust_env=False) as client:
            deadline = asyncio.get_running_loop().time() + 15
            while True:
                if child.returncode is not None:
                    raise RuntimeError(f"{name} exited during startup ({child.returncode})")
                if asyncio.get_running_loop().time() > deadline:
                    raise RuntimeError(f"{name} startup timed out")
                try:
                    r = await client.get(f"http://127.0.0.1:{port}/health")
                    if r.is_success and r.json().get("node") == name:
                        break
                except (httpx.HTTPError, ValueError):
                    pass
                await asyncio.sleep(0.08)
        yield child
    finally:
        child.stdin.close()
        try:
            await asyncio.wait_for(child.wait(), 14)
        except asyncio.TimeoutError:
            if child.returncode is None:
                child.kill()
            await child.wait()


def main():
    import runpy
    import signal
    import threading

    module = MODULES[sys.argv.pop(1)]

    def watch_parent():
        # The proxy alone owns the write end. EOF also covers an abrupt parent exit.
        sys.stdin.buffer.read()
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=watch_parent, daemon=True).start()
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    main()
