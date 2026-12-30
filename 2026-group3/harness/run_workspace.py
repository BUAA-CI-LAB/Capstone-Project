from .run_studyos_files import main

ORDER = ('todos', 'focus', 'restore', 'transfer')

if __name__ == '__main__':
    raise SystemExit(main(ORDER, 's04'))
