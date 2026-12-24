#!/bin/bash
# entrypoint.sh: Start virtual framebuffer for headless rendering
if [ -n "$USE_XVFB" ]; then
    echo "Starting Xvfb on display :99..."
    Xvfb :99 -screen 0 1280x720x24 -ac +extension GLX +render -noreset > /dev/null 2>&1 &
    export DISPLAY=:99
fi

exec "$@"
