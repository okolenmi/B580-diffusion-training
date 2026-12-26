"""What the server and a graph worker process agree on: the run's job, its event file, its command folder and a standby worker's folder.

``graph_run`` (server side) and ``graph_worker`` (the process) both import from here and not from each other's side of it.
"""
