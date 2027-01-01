"""Release-gated all-layer Metal capture for four partitions of [0, 42, 42]."""
import all_layers
import layer_sequence_compare


TEST = "inspect::joined_zero::pinned_layer_sequence"


def main():
    case = {
        "tokens": [0, 42, 42],
        "positions": [0, 1, 2],
        "partitions": ["3", "1+1+1", "1+2", "2+1"],
    }
    all_layers.capture(__doc__, TEST, "TETANUS_LAYER_SEQUENCE", layer_sequence_compare,
                       case, require_cpu=False, build_timeout=120, worker_timeout=420)


if __name__ == "__main__":
    main()
