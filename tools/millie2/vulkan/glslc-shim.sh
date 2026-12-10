#!/usr/bin/env bash
# glslc-compatible front end for glslangValidator (the system glslc is too old
# for GL_KHR_cooperative_matrix; glslang 16.x compiles the same sources).
set -euo pipefail
env=vulkan1.0
out=""
src=""
dep=""
inc=()
args=("$@")
i=0
while [ $i -lt ${#args[@]} ]; do
  a="${args[$i]}"
  case "$a" in
    --target-env=*) env="${a#--target-env=}" ;;
    -o) i=$((i+1)); out="${args[$i]}" ;;
    -I*) inc+=("$a") ;;
    -D*) inc+=("$a") ;;
    -MF) i=$((i+1)); dep="${args[$i]}" ;;
    -MD) ;;
    -O*|-g|-S) ;;
    -*) ;;
    *) src="$a" ;;
  esac
  i=$((i+1))
done
/usr/local/bin/glslangValidator -V --target-env "$env" ${inc[@]+"${inc[@]}"} -o "$out" "$src"
status=$?
if [ -n "$dep" ] && [ $status -eq 0 ]; then
  # glslangValidator has no dependency output; the helper headers sit beside the source.
  printf '%s: %s' "$out" "$src" > "$dep"
  for header in "$(dirname "$src")"/*.glsl; do printf ' %s' "$header" >> "$dep"; done
  printf '\n' >> "$dep"
fi
exit $status
