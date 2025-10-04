from nasa_exoplanet.cli import build_parser


def test_cli_subcommands_present():
    parser = build_parser()
    expected = ['train','predict','fetch-latest','news','monitor']
    parsed = []
    for cmd in expected:
        args = parser.parse_args([cmd])
        parsed.append(args.command)
    assert set(parsed) == set(expected)
