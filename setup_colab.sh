#!/usr/bin/env bash
set -e
apt-get update -qq
apt-get install -y -qq ffmpeg fonts-dejavu-core fonts-liberation >/dev/null
pip install -q -r requirements.txt
echo "SETUP COMPLETE: Atlas Unfolded CPU Auto-Director is ready."
