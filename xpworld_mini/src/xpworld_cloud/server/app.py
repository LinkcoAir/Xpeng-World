#!/usr/bin/env python3
"""
xpworld_cloud/server/app.py
Cloud server for XP World Mini — fleet learning backend.
Receives scenarios from vehicles, performs incremental training,
and serves updated models.

Run:
    pip install -r requirements.txt
    python app.py
"""

import os
import sys
import json
import time
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from pymongo import MongoClient
import torch
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='[SERVER] %(asctime)s %(levelname)s: %(message)s',
)
logger = logging.getLogger('xpworld_server')

app = FastAPI(
    title='XP World Mini Cloud Server',
    description='Fleet learning backend for XP World Mini',
    version='1.0.0',
)

# ---- Configuration ----
MODELS_DIR = Path(os.environ.get('XWORLD_MODELS_DIR', './models'))
MODELS_DIR.mkdir(exist_ok=True)

MONGO_URI = os.environ.get('XWORLD_MONGO_URI', 'mongodb://localhost:27017')
MIN_SCENARIOS_FOR_TRAINING = int(
    os.environ.get('XWORLD_MIN_SCENARIOS', '100')
)
TRAINING_COOLDOWN = int(os.environ.get('XWORLD_COOLDOWN', '300'))  # seconds

# ---- Database ----
try:
    mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    mongo_client.server_info()
    db = mongo_client['xpworld']
    scenarios_col = db['scenarios']
    models_col = db['model_versions']
    vehicles_col = db['vehicles']
    logger.info('Connected to MongoDB')
except Exception:
    logger.warning('MongoDB not available, using in-memory storage')
    mongo_client = None
    db = None

    # In-memory fallback
    class InMemoryCollection:
        def __init__(self):
            self.data = []
            self._lock = Lock()

        def insert_one(self, doc):
            with self._lock:
                doc['_id'] = len(self.data)
                self.data.append(doc)

        def find(self, query=None):
            with self._lock:
                results = []
                for d in self.data:
                    if query is None:
                        results.append(d)
                    elif all(d.get(k) == v for k, v in query.items()):
                        results.append(d)
                return results

        def count_documents(self, query=None):
            return len(self.find(query))

        def update_many(self, query, update):
            with self._lock:
                for d in self.data:
                    match = all(d.get(k) == v for k, v in query.items())
                    if match:
                        if '$set' in update:
                            d.update(update['$set'])

    scenarios_col = InMemoryCollection()
    models_col = InMemoryCollection()
    vehicles_col = InMemoryCollection()

# ---- Model state ----
current_model_version = 1
last_training_time = 0
training_lock = Lock()


def _get_model_path(version):
    return MODELS_DIR / f'world_model_v{version}.pt'


def _get_active_model_path():
    return MODELS_DIR / 'xpworld_trajectory_predictor.pt'


# ---- Initialize first model ----
initial_model_path = _get_model_path(1)
if not initial_model_path.exists():
    # Create a dummy model file for bootstrap
    logger.info('Creating bootstrap model v1...')
    # Try to use the training module
    try:
        sys.path.insert(
            0,
            str(Path(__file__).resolve().parent.parent.parent
                / 'xpworld_world_model' / 'xpworld_world_model'),
        )
        from model import TrajectoryTransformer

        model = TrajectoryTransformer(
            input_dim=3, output_dim=2, d_model=128, obs_len=50, pred_len=30
        )
        torch.save(model.state_dict(), str(initial_model_path))
        logger.info(f'Created bootstrap model at {initial_model_path}')
    except Exception as e:
        logger.error(f'Could not create bootstrap model: {e}')
        # Create empty file as placeholder
        initial_model_path.touch()

# Symlink/copy active model
active = _get_active_model_path()
if not active.exists():
    if sys.platform == 'win32':
        import shutil
        shutil.copy2(str(initial_model_path), str(active))
    else:
        os.symlink(str(initial_model_path), str(active))

models_col.insert_one({
    'version': 1,
    'timestamp': datetime.now().isoformat(),
    'scenario_count': 0,
})


# =========================================================================
# API Endpoints
# =========================================================================

@app.get('/')
def root():
    return {
        'service': 'XP World Mini Cloud Server',
        'version': '1.0.0',
        'model_version': current_model_version,
        'scenarios': _count_scenarios(),
    }


@app.get('/health')
def health():
    return {'status': 'healthy', 'model_version': current_model_version}


@app.get('/check_update')
def check_update():
    """Vehicles call this to check if a new model is available."""
    return {
        'current_version': current_model_version,
        'download_url': f'/model/{current_model_version}',
        'model_size_kb': (
            os.path.getsize(str(_get_model_path(current_model_version))) // 1024
            if _get_model_path(current_model_version).exists()
            else 0
        ),
    }


@app.get('/model/{version}')
def download_model(version: int):
    """Download a specific model version."""
    model_path = _get_model_path(version)
    if not model_path.exists():
        raise HTTPException(status_code=404, detail=f'Model v{version} not found')

    return FileResponse(
        str(model_path),
        media_type='application/octet-stream',
        filename=f'world_model_v{version}.pt',
    )


@app.post('/upload_scenario')
async def upload_scenario(scenario: dict):
    """Vehicle uploads a dangerous/novel scenario."""
    scenario['upload_time'] = datetime.now().isoformat()
    scenario['scenario_hash'] = hashlib.md5(
        json.dumps(scenario, sort_keys=True, default=str).encode()
    ).hexdigest()

    # Deduplicate
    existing = _count_scenarios({'scenario_hash': scenario['scenario_hash']})
    if existing > 0:
        return {
            'status': 'duplicate',
            'message': 'Scenario already exists',
        }

    scenarios_col.insert_one(scenario)
    total = _count_scenarios()
    new_since_training = _count_scenarios({'trained': {'$ne': True}})

    logger.info(
        f'Received scenario: {scenario.get("scenario_hash", "?")[:8]}... '
        f'Total: {total}, New since training: {new_since_training}'
    )

    return {
        'status': 'ok',
        'total_scenarios': total,
        'new_since_training': new_since_training,
    }


@app.post('/trigger_training')
def trigger_training():
    """Manually or automatically trigger incremental training."""
    global current_model_version, last_training_time

    with training_lock:
        # Check cooldown
        elapsed = time.time() - last_training_time
        if elapsed < TRAINING_COOLDOWN:
            return {
                'status': 'cooldown',
                'message': f'Training cooldown active. '
                           f'Wait {TRAINING_COOLDOWN - elapsed:.0f}s',
            }

        new_scenarios = _count_scenarios({'trained': {'$ne': True}})
        if new_scenarios < MIN_SCENARIOS_FOR_TRAINING:
            return {
                'status': 'insufficient_data',
                'new_scenarios': new_scenarios,
                'required': MIN_SCENARIOS_FOR_TRAINING,
            }

        logger.info(
            f'Starting incremental training with {new_scenarios} new scenarios...'
        )

        try:
            # ---- Load existing model ----
            sys.path.insert(
                0,
                str(Path(__file__).resolve().parent.parent.parent
                    / 'xpworld_world_model' / 'xpworld_world_model'),
            )
            from model import TrajectoryTransformer

            model_path = str(_get_active_model_path())
            if os.path.exists(model_path) and os.path.getsize(model_path) > 100:
                model = TrajectoryTransformer(
                    input_dim=3, output_dim=2, d_model=128,
                    obs_len=50, pred_len=30,
                )
                model.load_state_dict(
                    torch.load(model_path, map_location='cpu'), strict=False
                )
            else:
                model = TrajectoryTransformer(
                    input_dim=3, output_dim=2, d_model=128,
                    obs_len=50, pred_len=30,
                )

            device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )
            model = model.to(device)
            model.train()

            # ---- Extract training data from scenarios ----
            # (Simplified: extract trajectory pairs from uploaded scenarios)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

            scenarios_list = scenarios_col.find({'trained': {'$ne': True}})
            train_count = 0

            for scenario in scenarios_list:
                predictions = scenario.get('predictions', {})
                tracks = scenario.get('tracks', {})

                for track_id, pred_data in predictions.items():
                    traj_x = pred_data.get('trajectory_x', [])
                    traj_y = pred_data.get('trajectory_y', [])

                    if len(traj_x) < 55:
                        continue  # Need obs + pred

                    # Build observation (past 50) and target (next 30)
                    obs_len = min(50, len(traj_x) - 30)
                    pred_len = min(30, len(traj_x) - obs_len)

                    obs = torch.tensor([
                        traj_x[:obs_len],
                        traj_y[:obs_len],
                        [0.0] * obs_len,  # heading = 0 placeholder
                    ]).float().T.unsqueeze(0).to(device)  # (1, obs_len, 3)

                    tgt = torch.tensor([
                        traj_x[obs_len:obs_len + pred_len],
                        traj_y[obs_len:obs_len + pred_len],
                    ]).float().T.unsqueeze(0).to(device)  # (1, pred_len, 2)

                    pred_out, conf = model(obs)
                    loss = torch.nn.functional.mse_loss(pred_out, tgt)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    train_count += 1

            logger.info(f'Trained on {train_count} trajectory samples')

            # ---- Save new model version ----
            new_version = current_model_version + 1
            new_path = _get_model_path(new_version)
            torch.save(model.state_dict(), str(new_path))

            # Update active model
            active_path = _get_active_model_path()
            if active_path.exists():
                active_path.unlink()
            if sys.platform == 'win32':
                import shutil
                shutil.copy2(str(new_path), str(active_path))
            else:
                os.symlink(str(new_path), str(active_path))

            # Mark scenarios as trained
            scenarios_col.update_many(
                {'trained': {'$ne': True}},
                {'$set': {'trained': True}},
            )

            # Record in model versions
            models_col.insert_one({
                'version': new_version,
                'timestamp': datetime.now().isoformat(),
                'scenario_count': _count_scenarios(),
                'train_samples': train_count,
            })

            current_model_version = new_version
            last_training_time = time.time()

            logger.info(f'✅ Training complete. New model: v{new_version}')

            return {
                'status': 'trained',
                'new_version': new_version,
                'train_samples': train_count,
            }

        except Exception as e:
            logger.error(f'Training failed: {e}', exc_info=True)
            return {
                'status': 'error',
                'message': str(e),
            }


@app.get('/stats')
def get_stats():
    """Get server statistics."""
    return {
        'current_model_version': current_model_version,
        'total_scenarios': _count_scenarios(),
        'trained_scenarios': _count_scenarios({'trained': True}),
        'pending_scenarios': _count_scenarios({'trained': {'$ne': True}}),
        'model_versions': _count_scenarios(models_col),
        'last_training': (
            datetime.fromtimestamp(last_training_time).isoformat()
            if last_training_time > 0 else 'never'
        ),
    }


@app.get('/vehicles')
def list_vehicles():
    """List registered vehicles."""
    vehicles = vehicles_col.find()
    return {'count': len(vehicles), 'vehicles': vehicles}


@app.post('/register_vehicle')
def register_vehicle(vehicle: dict):
    """Register a new vehicle in the fleet."""
    vehicle_id = vehicle.get('vehicle_id', 'unknown')
    vehicle['registered_at'] = datetime.now().isoformat()
    vehicles_col.insert_one(vehicle)
    logger.info(f'Vehicle registered: {vehicle_id}')
    return {'status': 'registered', 'vehicle_id': vehicle_id}


# =========================================================================
# Helpers
# =========================================================================

def _count_scenarios(query=None):
    """Count scenarios with optional query."""
    try:
        if hasattr(scenarios_col, 'count_documents'):
            return scenarios_col.count_documents(query or {})
        else:
            return len(scenarios_col.find(query))
    except Exception:
        return len(scenarios_col.find(query))


# =========================================================================
# Main
# =========================================================================

if __name__ == '__main__':
    import uvicorn

    port = int(os.environ.get('XWORLD_PORT', '8000'))
    host = os.environ.get('XWORLD_HOST', '0.0.0.0')

    logger.info(f'Starting XP World Cloud Server on {host}:{port}')
    uvicorn.run(app, host=host, port=port)
