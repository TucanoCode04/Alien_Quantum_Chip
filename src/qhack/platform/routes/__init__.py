"""HTTP routes, one module per area. create_app includes ROUTERS in this order."""

from . import account, admin, device, experiments, meta, submissions

ROUTERS = [
    meta.router,
    device.router,
    experiments.router,
    account.router,
    submissions.router,
    admin.router,
]

# Order and descriptions of the groups in the /docs console (public text: no hints!).
TAGS = [
    {"name": "meta", "description": "Is the server up? Download the Python client."},
    {"name": "device", "description": "What you are allowed to know about the chip, and prices."},
    {"name": "experiments", "description": "Run experiments. Each run adds to your query cost Q."},
    {"name": "calibration", "description": "Buy a noisy reading of one standard parameter."},
    {"name": "account", "description": "Your query cost, efficiency and scores."},
    {"name": "submissions", "description": "Task attempts (charged) and your discovery report."},
    {"name": "leaderboard", "description": "The live ranking (public)."},
    {"name": "admin", "description": "Organisers only."},
]
