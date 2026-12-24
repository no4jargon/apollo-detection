#!/bin/bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
jetson_host=${JETSON_HOST:-192.168.55.1}
jetson_user=${JETSON_USER:-jetson}
camera_topic=${JETSON_CAMERA_TOPIC:-/camera/image_color}
local_port=${JETSON_LOCAL_PORT:-8765}
remote_port=${JETSON_REMOTE_PORT:-8765}

for port in "$local_port" "$remote_port"; do
    if ! [[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
        printf 'Invalid preview port %s. Use a number from 1 to 65535.\n' "$port" >&2
        exit 2
    fi
done

stream_token=$(openssl rand -hex 16)
stream_url="http://127.0.0.1:${local_port}/${stream_token}/stream.mjpg"

camera_source=$(<"$script_dir/camera_stream.py")
printf -v python_command '%q ' /usr/bin/python3 -u -c "$camera_source" \
    --port "$remote_port" --token "$stream_token" --topic "$camera_topic"
printf -v remote_command '/bin/bash -c %q' \
    "source /opt/ros/humble/setup.bash && exec $python_command"

printf 'Connecting to %s@%s. Press Ctrl+C to stop the preview.\n' "$jetson_user" "$jetson_host"
ssh -tt \
    -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=5 \
    -o ServerAliveInterval=10 -o ServerAliveCountMax=2 \
    -L "127.0.0.1:${local_port}:127.0.0.1:${remote_port}" \
    -- "$jetson_user@$jetson_host" "$remote_command" |
while IFS= read -r line; do
    line=${line%$'\r'}
    if [[ "$line" == JETSON_PREVIEW_READY ]]; then
        printf '\nLive camera URL\n%s\n\n' "$stream_url"
        if [[ ${JETSON_OPEN_BROWSER:-1} != 0 ]] && ! /usr/bin/open "$stream_url"; then
            printf 'Open the URL above in your browser.\n' >&2
        fi
    else
        printf '%s\n' "$line"
    fi
done
