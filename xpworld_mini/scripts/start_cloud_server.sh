#!/bin/bash
# start_cloud_server.sh — Launch the cloud server for fleet learning

cd $(dirname $0)/../src/xpworld_cloud/server
pip install -r requirements.txt
python app.py
