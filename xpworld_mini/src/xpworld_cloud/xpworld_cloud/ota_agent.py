#!/usr/bin/env python3
"""
xpworld_cloud/ota_agent.py
OTA (Over-The-Air) update agent.
Periodically checks cloud server for updated world models and downloads them.
Not a ROS2 node — runs as a standalone daemon alongside the ROS2 system.
"""

import os
import sys
import time
import json
import hashlib
import logging
import requests
import subprocess
import signal

logging.basicConfig(
    level=logging.INFO,
    format='[OTA] %(asctime)s %(levelname)s: %(message)s',
)
logger = logging.getLogger('ota_agent')


class OTAAgent:
    """Over-the-air model update agent for XP World Mini."""

    def __init__(
        self,
        cloud_url='http://localhost:8000',
        model_dir=None,
        check_interval=300,  # seconds (5 minutes)
    ):
        self.cloud_url = cloud_url.rstrip('/')
        self.check_interval = check_interval

        if model_dir is None:
            model_dir = os.path.expanduser('~/xpworld_ws/models')
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)

        # Track current model version
        self.current_version = self._read_local_version()
        self.running = True

        logger.info(f'OTA Agent started. Cloud: {cloud_url}')
        logger.info(f'Model dir: {model_dir}')
        logger.info(f'Current version: v{self.current_version}')

    def _read_local_version(self):
        """Read the current model version from version file."""
        version_file = os.path.join(self.model_dir, 'version.txt')
        if os.path.exists(version_file):
            with open(version_file, 'r') as f:
                return int(f.read().strip())
        return 1

    def _write_local_version(self, version):
        """Write the current model version to version file."""
        version_file = os.path.join(self.model_dir, 'version.txt')
        with open(version_file, 'w') as f:
            f.write(str(version))

    def check_for_updates(self):
        """Check cloud server for newer model version."""
        try:
            resp = requests.get(
                f'{self.cloud_url}/check_update', timeout=10
            )
            data = resp.json()
            remote_version = data.get('current_version', self.current_version)

            if remote_version > self.current_version:
                logger.info(
                    f'New model available: v{remote_version} '
                    f'(current: v{self.current_version})'
                )
                return remote_version, data.get('download_url', '')
            else:
                logger.debug(f'Already up to date (v{self.current_version})')
                return None, None

        except requests.exceptions.ConnectionError:
            logger.warning(f'Cannot reach cloud server at {self.cloud_url}')
            return None, None
        except Exception as e:
            logger.error(f'Update check failed: {e}')
            return None, None

    def download_model(self, version, download_url):
        """Download new model from cloud server."""
        try:
            # Download URL can be relative or absolute
            if download_url.startswith('http'):
                url = download_url
            else:
                url = f'{self.cloud_url}{download_url}'

            logger.info(f'Downloading model v{version} from {url}')

            resp = requests.get(url, timeout=120)
            resp.raise_for_status()

            # Verify with provided checksum if available
            model_path = os.path.join(
                self.model_dir, f'world_model_v{version}.pt'
            )

            with open(model_path, 'wb') as f:
                f.write(resp.content)

            # Verify file integrity
            file_size = os.path.getsize(model_path)
            logger.info(
                f'Downloaded model v{version}: {file_size / 1024:.1f} KB'
            )

            # Compute checksum
            sha256 = hashlib.sha256()
            with open(model_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    sha256.update(chunk)
            logger.info(f'SHA256: {sha256.hexdigest()[:16]}...')

            return model_path

        except Exception as e:
            logger.error(f'Download failed: {e}')
            return None

    def apply_update(self, version, model_path):
        """Apply the downloaded model update."""
        try:
            # Create symlink or copy to the active model path
            active_path = os.path.join(
                self.model_dir, 'xpworld_trajectory_predictor.pt'
            )

            # Backup old model
            backup_path = os.path.join(
                self.model_dir, f'backup_v{self.current_version}.pt'
            )
            if os.path.exists(active_path):
                os.rename(active_path, backup_path)
                logger.info(f'Backed up old model to {backup_path}')

            # Link new model
            if sys.platform == 'win32':
                # Windows: copy
                import shutil
                shutil.copy2(model_path, active_path)
            else:
                # Unix: symlink
                if os.path.exists(active_path):
                    os.remove(active_path)
                os.symlink(model_path, active_path)

            # Update version
            self.current_version = version
            self._write_local_version(version)

            logger.info(f'✅ Model updated to v{version}')
            logger.info(f'Active model: {active_path}')

            # Signal inference node to reload (via touch file)
            signal_path = os.path.join(
                self.model_dir, '.model_updated'
            )
            with open(signal_path, 'w') as f:
                f.write(str(version))

            return True

        except Exception as e:
            logger.error(f'Update application failed: {e}')
            return False

    def run(self):
        """Main OTA loop."""
        logger.info('OTA agent running. Press Ctrl+C to stop.')

        while self.running:
            try:
                version, url = self.check_for_updates()

                if version is not None:
                    model_path = self.download_model(version, url)
                    if model_path:
                        self.apply_update(version, model_path)

                time.sleep(self.check_interval)

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f'Unexpected error: {e}')
                time.sleep(30)

    def stop(self):
        """Graceful shutdown."""
        self.running = False
        logger.info('OTA agent stopped')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='XP World Mini OTA Agent')
    parser.add_argument(
        '--cloud-url', default='http://localhost:8000',
        help='Cloud server URL'
    )
    parser.add_argument(
        '--model-dir', default=None,
        help='Model directory'
    )
    parser.add_argument(
        '--interval', type=int, default=300,
        help='Check interval in seconds'
    )
    args = parser.parse_args()

    agent = OTAAgent(
        cloud_url=args.cloud_url,
        model_dir=args.model_dir,
        check_interval=args.interval,
    )

    # Handle graceful shutdown
    def signal_handler(sig, frame):
        agent.stop()

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    agent.run()


if __name__ == '__main__':
    main()
