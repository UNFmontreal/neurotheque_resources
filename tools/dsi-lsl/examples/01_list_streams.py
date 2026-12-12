"""Print every visible LSL stream — sanity check that dsi2lsl is publishing."""
from dsi_lsl.stream import list_streams, pretty_print

if __name__ == "__main__":
    print(pretty_print(list_streams(timeout=2.0)))
