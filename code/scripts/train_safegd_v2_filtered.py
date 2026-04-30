import os


def inject_default_extras(default_pairs):
    argv = [os.sys.argv[0]]
    for key, value in default_pairs:
        argv.extend([f'--{key}', str(value)])
    argv.extend(os.sys.argv[1:])
    os.sys.argv = argv


inject_default_extras([
    ('method', 'safegd_cfm_v2_filtered'),
])


from train import main  # noqa: E402


main()
