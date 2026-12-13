# Test the Docker image locally (Windows / PowerShell)

Goal: prove the container builds and serves the site on your machine before you put it on a host.
The same image is what the host will run.

## 0. One-time setup
1. Install **Docker Desktop** (docker.com). On Windows it uses WSL 2; accept the prompts, then reboot if asked.
2. Start Docker Desktop and wait until it says it is running.
3. In PowerShell check it works:
   ```powershell
   docker --version
   docker run --rm hello-world
   ```

## 1. Build (first time takes several minutes; Open3D is a large download)
From the repo folder (the one containing `Dockerfile`):
```powershell
docker build -t hangar-scan .
```
You should see `hangar reference cloud ready for ...` near the end. That step pre-builds the hangar map so the
first visitor does not wait for it.

## 2. Run
```powershell
docker run --rm --name hangar-scan -p 8000:8000 --memory 6g --cpus 2 hangar-scan
```
Open <http://localhost:8000>. This is the **final page** only: `DEV_MODE` is off inside the container.
Leave `MISSION_MAX_VIEWS` unset (the container does not inherit your PowerShell variables anyway).

## 3. Checks (use a second PowerShell window)
```powershell
curl http://localhost:8000/healthz                 # {"ok":true,"hangar":"hangar_standin.stl",...,"dev_mode":false}
curl -I http://localhost:8000/dev.html             # must be 403 Forbidden (dev console is not public)
docker ps                                          # STATUS should become "healthy" after about a minute
```
Then in the browser:
- [ ] The page loads with the light theme and the viewer is not blank.
- [ ] Upload an STL (try `aircraft_standin.stl` first, then a larger one) and run it. A full mission can take a few minutes.
- [ ] The result shows a point cloud, robot paths, the playback bar and the summary.
- [ ] Upload a file that is too big for the hangar (the HO train with units = meters): you should get the "does not fit" message, not a hang.

## 4. Stop it
`Ctrl+C` in the window running the container, or from any window:
```powershell
docker stop hangar-scan
```
(`--rm` removes the container afterwards.)

## 5. Useful commands
```powershell
docker logs hangar-scan            # server output
docker stats hangar-scan           # live CPU and memory use while a mission runs
docker images                      # image size (should be well under 2 GB)
```

## Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| `docker: command not found` / daemon not running | Start Docker Desktop and wait for it to finish starting. |
| Build fails during `pip install` | Network hiccup: rerun `docker build`. Persistent: send me the last 20 lines. |
| Build fails at `warm_cache.py` | Hangar file missing: `assets/hangar_standin.stl` (or `assets/hangar.stl`) must exist. |
| Container exits when a big mission starts | Out of memory: raise Docker Desktop memory (Settings > Resources) or `--memory`. |
| Port 8000 already in use | Stop your local `uvicorn`, or use `-p 8080:8000` and browse to port 8080. |
| Page loads but the 3D view is blank | The browser could not fetch three.js from the CDN; check your connection or ad blocker. |

## Notes for deployment
- Run **one** instance with **one** worker: job state is in memory.
- Give it at least 2 vCPUs and about 4-6 GB RAM.
- The image contains only the hangar STL. Swap in the real `assets/hangar.stl` when you have it and rebuild.
- Set `PORT` if the host requires a specific port; the container reads it.
