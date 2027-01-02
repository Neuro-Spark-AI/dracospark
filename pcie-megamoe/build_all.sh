#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash build.sh g4mid128 g4mid64 island7 paired8 probe shared4 span stripe7
