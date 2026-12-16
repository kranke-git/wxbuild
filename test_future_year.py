import unittest
from unittest.mock import patch

from epwclass import EPWFile, epw_collection


def collection(kind, periods):
    group = epw_collection.__new__(epw_collection)
    group.obj_type = kind
    group.data_directory = "."
    group.files = [
        EPWFile("example.epw", kind, "example", year_range=(start, end),
                avgYear=round((start + end) / 2), _skip_post=True)
        for start, end in periods
    ]
    if kind == "amy":
        group.amy_years = [file.avgYear for file in group.files]
    return group


class FutureYearTests(unittest.TestCase):
    def test_all_tracks(self):
        for kind in ("tmy", "ptmy", "rmy", "amy"):
            with self.subTest(kind=kind):
                periods = [(y, y) for y in range(2009, 2024)] if kind == "amy" else [(2009, 2023)]
                group = collection(kind, periods)
                self.assertEqual(group.max_future_year, 2093)
                for year in (2094, 2100):
                    with self.assertRaisesRegex(ValueError, "2093"):
                        group.with_futureShifts({"futyear": year}, saveflag=True)

                targets = []

                def record_shift(file, directory, params, savedir):
                    targets.append(params["futyear"])
                    return file

                params = {"futyear": 2093}
                with patch("epwclass.os.path.exists", return_value=True), \
                     patch.object(EPWFile, "with_futureShift", record_shift):
                    group.with_futureShifts(params)
                self.assertEqual(targets, list(range(2086, 2101)) if kind == "amy" else [2093])
                self.assertEqual(params, {"futyear": 2093})

    def test_individual_file_and_mixed_windows(self):
        group = collection("ptmy", [(2020, 2020), (2000, 2020)])
        self.assertEqual(group.files[0].max_future_year, 2100)
        self.assertEqual(group.max_future_year, 2090)
        with self.assertRaisesRegex(ValueError, "2090"):
            group.files[1].with_futureShift(".", {"futyear": 2091})

    def test_irregular_amy_years(self):
        group = collection("amy", [(y, y) for y in (2000, 2001, 2011)])
        self.assertEqual(group.max_future_year, 2093)
