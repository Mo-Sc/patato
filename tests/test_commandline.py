#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import argparse


class TestCommandLine(unittest.TestCase):
    def setUp(self) -> None:
        # The scripts write to the scans they process, so work on copies of the test data
        tests = Path(__file__).parent
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        shutil.copy(tests / "test_data.hdf5", folder.name)
        shutil.copytree(
            tests / "test_data_ithera", Path(folder.name) / "test_data_ithera"
        )
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        Path("test_pipeline_folder").mkdir()

    @mock.patch(
        "argparse.ArgumentParser.parse_args",
        return_value=argparse.Namespace(
            input="test_data_ithera/Scan_9",
            output="test_pipeline_folder",
            update=False,
            name=False,
        ),
    )
    def test_import_ithera(self, mock_args):
        from patato.convenience_scripts.convert_binary_to_hdf5 import main

        main()

    @mock.patch(
        "argparse.ArgumentParser.parse_args",
        return_value=argparse.Namespace(
            input=".",
            speed=None,
            output=None,
            preset=None,
            run=None,
            wavelength=None,
            repeat=True,
            highpass=None,
            lowpass=None,
            clear=False,
            ipasc=False,
            debug=False,
        ),
    )
    def test_process_msot(self, mock_args):
        from patato.convenience_scripts.process_msot import main

        main()

    @mock.patch(
        "argparse.ArgumentParser.parse_args",
        return_value=argparse.Namespace(
            input=".",
            wavelength=[],
            wavelengthindices=[],
            preset=None,
            clear=True,
            filter=None,
        ),
    )
    def test_unmix(self, mock_args):
        from patato.convenience_scripts.unmix import main

        main()
