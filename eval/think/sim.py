import os
from appworld import update_root
import uvicorn

update_root(os.environ["APPWORLD_ROOT"])
from appworld.serve.environment import app

uvicorn.run(app, host="127.0.0.1", port=8188)
