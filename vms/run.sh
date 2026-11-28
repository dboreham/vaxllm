#!/bin/sh
# Start the VAXLLM MicroVAX 3900 emulator. Console is on telnet port 2300 (see vax.ini).
cd "$(dirname "$0")" || exit 1
echo "Console: telnet localhost 2300   (or: tail -f $(pwd)/console.log)"
echo "Extra terminals: telnet localhost 2310"
echo "Ctrl-E here stops the simulator at sim> ; type 'exit' there to quit, 'cont' to resume."
exec ../tools/open-simh/BIN/vax vax.ini
