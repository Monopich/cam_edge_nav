"""Offline tests for spoken-place navigation: polyline, 3 km filter, route normalizing, turn-by-turn guidance."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.maps_api import (
    choose_best_bilingual_transcript,
    clean_spoken_place_query,
    collapse_khmer_spaces,
    expand_khmer_place_queries,
)
from src.navigation import (
    Navigator,
    annotate_candidates,
    bearing_deg,
    decode_polyline,
    encode_polyline,
    haversine_m,
    normalize_google_route,
    normalize_osrm_route,
    search_prompt,
)

# An L-shaped walk in Phnom Penh: ~200 m north, turn right, ~150 m east
START = (11.5500, 104.9200)
CORNER = (11.5518, 104.9200)
END = (11.5518, 104.92138)


def osrm_json() -> dict:
    return {"code": "Ok", "routes": [{
        "distance": 350.0, "duration": 300.0,
        "geometry": {"coordinates": [[START[1], START[0]], [CORNER[1], CORNER[0]], [END[1], END[0]]]},
        "legs": [{"steps": [
            {"distance": 200, "name": "St 1", "maneuver": {"type": "depart", "location": [START[1], START[0]]}},
            {"distance": 150, "name": "St 2", "maneuver": {"type": "turn", "modifier": "right", "location": [CORNER[1], CORNER[0]]}},
            {"distance": 0, "name": "", "maneuver": {"type": "arrive", "location": [END[1], END[0]]}},
        ]}],
    }]}


def walk(nav: Navigator, step_m: float = 5.0, sec_per_step: float = 4.0) -> list[dict]:
    states, prev, along, t = [], None, 0.0, 0.0
    while along <= nav.total + step_m:
        lat, lon = nav.point_at(along)
        heading = bearing_deg(prev[0], prev[1], lat, lon) if prev and haversine_m(*prev, lat, lon) > 0.5 else None
        states.append(nav.update(lat, lon, heading=heading, accuracy=5.0, now=t))
        prev, along, t = (lat, lon), along + step_m, t + sec_per_step
    return states


class NavigationTests(unittest.TestCase):
    def test_polyline_decode_matches_google_reference_and_round_trips(self) -> None:
        pts = decode_polyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
        self.assertEqual(pts, [(38.5, -120.2), (40.7, -120.95), (43.252, -126.453)])
        rounded = [(round(a, 5), round(b, 5)) for a, b in [START, CORNER, END]]
        self.assertEqual(decode_polyline(encode_polyline([START, CORNER, END])), rounded)

    def test_places_beyond_3km_are_excluded_but_reported_as_too_far(self) -> None:
        raw = [
            {"name": "Near Cafe", "lat": 11.5590, "lon": 104.9200},    # ~1.0 km north
            {"name": "Far Market", "lat": 11.5950, "lon": 104.9200},   # ~5.0 km north
        ]
        within, too_far = annotate_candidates(raw, *START, radius_m=3000, lang="km")
        self.assertEqual([c["name"] for c in within], ["Near Cafe"])
        self.assertEqual(too_far["name"], "Far Market")
        self.assertIn("រកឃើញ Near Cafe", within[0]["prompt"])

        only_far, far = annotate_candidates(raw[1:], *START, radius_m=3000, lang="km")
        self.assertEqual(only_far, [])
        self.assertIn("លើសពី 3 គីឡូម៉ែត្រ", search_prompt("Far Market", only_far, far, "km"))

    def test_google_and_osrm_routes_normalize_to_the_same_turn(self) -> None:
        google = {"routes": [{
            "distanceMeters": 350, "duration": "300s",
            "polyline": {"encodedPolyline": encode_polyline([START, CORNER, END])},
            "legs": [{"steps": [
                {"distanceMeters": 200, "startLocation": {"latLng": {"latitude": START[0], "longitude": START[1]}},
                 "navigationInstruction": {"maneuver": "DEPART"}},
                {"distanceMeters": 150, "startLocation": {"latLng": {"latitude": CORNER[0], "longitude": CORNER[1]}},
                 "navigationInstruction": {"maneuver": "TURN_RIGHT"}},
            ]}],
        }]}
        for route in (normalize_google_route(google), normalize_osrm_route(osrm_json())):
            nav = Navigator(route, "Cafe", *END, lang="km")
            self.assertEqual([m["type"] for m in nav.maneuvers], ["right"])
            self.assertAlmostEqual(nav.maneuvers[0]["along"], 200.0, delta=3.0)

    def test_full_walk_gives_khmer_turn_by_turn_then_arrival_once(self) -> None:
        nav = Navigator(normalize_osrm_route(osrm_json()), "ហាងកាហ្វេ", *END, lang="km")
        states = walk(nav)
        spoken = [s["speak"] for s in states if s["speak"]]

        self.assertIn("ដើរត្រង់ 200 ម៉ែត្រ រួចបត់ស្តាំ។", spoken[0])
        self.assertTrue(any("ម៉ែត្រទៀត បត់ស្តាំ" in s for s in spoken), spoken)
        self.assertTrue(any(s == "បត់ស្តាំ ឥឡូវនេះ។" for s in spoken), spoken)
        self.assertTrue(any(s.startswith("ដើរត្រង់ 150 ម៉ែត្រ") for s in spoken), spoken)
        self.assertEqual(states[-1]["status"], "arrived")
        self.assertEqual(sum("មកដល់" in s for s in spoken), 1)

    def test_off_route_needs_two_fixes_and_weak_gps_never_triggers_it(self) -> None:
        nav = Navigator(normalize_osrm_route(osrm_json()), "Cafe", *END, lang="km")
        nav.update(*START, accuracy=5.0, now=0.0)
        away = (START[0] + 0.0003, START[1] + 60 / 109065)   # ~60 m east of the route line
        self.assertEqual(nav.update(*away, accuracy=5.0, now=1.0)["status"], "navigating")
        self.assertEqual(nav.update(*away, accuracy=5.0, now=2.0)["status"], "off_route")

        weak = Navigator(normalize_osrm_route(osrm_json()), "Cafe", *END, lang="km")
        for t in range(4):
            self.assertNotEqual(weak.update(*away, accuracy=150.0, now=float(t))["status"], "off_route")

    def test_steering_tap_points_back_toward_the_route(self) -> None:
        nav = Navigator(normalize_osrm_route(osrm_json()), "Cafe", *END, lang="en")
        facing_east = nav.update(*START, heading=90.0, accuracy=5.0, now=0.0)   # route goes north
        self.assertEqual(facing_east["steer"]["ear"], "left")
        facing_north = nav.update(*START, heading=0.0, accuracy=5.0, now=1.0)
        self.assertEqual(facing_north["steer"]["ear"], "none")
        self.assertTrue(facing_north["steer"]["aligned"])

    def test_steering_hysteresis_and_uturn_lock_prevent_left_right_flicker(self) -> None:
        nav = Navigator(normalize_osrm_route(osrm_json()), "Cafe", *END, lang="km")
        # Facing nearly opposite (South ~180 deg while route goes North 0 deg): +-6 deg sway across 180
        # must NOT flip between left and right!
        s1 = nav.update(*START, heading=175.0, accuracy=5.0, now=0.0)
        first_ear = s1["steer"]["ear"]
        self.assertIn(first_ear, ("left", "right"))
        s2 = nav.update(*START, heading=185.0, accuracy=5.0, now=1.0)
        s3 = nav.update(*START, heading=176.0, accuracy=5.0, now=2.0)
        self.assertEqual(s2["steer"]["ear"], first_ear)
        self.assertEqual(s3["steer"]["ear"], first_ear)

        # Hysteresis band (14..25 deg): stays active at 19 deg while turning, stops cleanly at <= 14 deg
        nav2 = Navigator(normalize_osrm_route(osrm_json()), "Cafe", *END, lang="km")
        self.assertEqual(nav2.update(*START, heading=32.0, accuracy=5.0, now=0.0)["steer"]["ear"], "left")
        self.assertEqual(nav2.update(*START, heading=19.0, accuracy=5.0, now=1.0)["steer"]["ear"], "left")
        done = nav2.update(*START, heading=10.0, accuracy=5.0, now=2.0)
        self.assertEqual(done["steer"]["ear"], "none")
        self.assertTrue(done["steer"]["aligned"])

    def test_fast_step_across_corner_still_announces_turn_now(self) -> None:
        nav = Navigator(normalize_osrm_route(osrm_json()), "ហាងកាហ្វេ", *END, lang="km")
        states = walk(nav, step_m=12.0, sec_per_step=2.0)  # Large 12 m steps jumping across 9 m turn zone
        spoken = [s["speak"] for s in states if s["speak"]]
        self.assertTrue(any(s == "បត់ស្តាំ ឥឡូវនេះ។" for s in spoken), spoken)

    def test_khmer_spoken_sentence_cleaning_and_cambodia_alias_expansion(self) -> None:
        # Natural spoken Khmer carrier phrase + STT-inserted spaces between Khmer words
        raw = "សូម នាំ ផ្លូវ ខ្ញុំ ទៅ ផ្សារ ធំ ថ្មី ផង"
        cleaned = clean_spoken_place_query(raw)
        self.assertEqual(collapse_khmer_spaces(cleaned), "ផ្សារធំថ្មី")
        variants = expand_khmer_place_queries(raw)
        self.assertIn("Central Market", variants)
        self.assertIn("ផ្សារធំថ្មី", variants)

        # Colloquial RUPP / Techno / generic POI category spoken in Khmer
        self.assertIn("Institute of Technology of Cambodia", expand_khmer_place_queries("ទៅ សាលា តិចណូ"))
        self.assertIn("cafe", expand_khmer_place_queries("រក ហាង កាហ្វេ នៅ ជិត នេះ"))
        self.assertIn("Hun Sen Library", expand_khmer_place_queries("បណ្ណាល័យ ហ៊ុន សែន"))

    def test_english_acronyms_rupp_ifl_and_bilingual_stt_arbitration(self) -> None:
        # Spoken English letter-by-letter acronyms & phonetic variants
        self.assertEqual(clean_spoken_place_query("take me to R U P P please"), "RUPP")
        self.assertIn("Royal University of Phnom Penh", expand_khmer_place_queries("R. U. P. P."))
        self.assertIn("Royal University of Phnom Penh", expand_khmer_place_queries("are you pp"))
        self.assertEqual(clean_spoken_place_query("go to I F L"), "IFL")
        self.assertIn("Institute of Foreign Languages", expand_khmer_place_queries("I F L"))
        self.assertIn("Institute of Technology of Cambodia", expand_khmer_place_queries("ITC"))

        # Mixed Khmer carrier phrase + English acronym ("នាំផ្លូវទៅ IFL", "ទៅ RUPP")
        self.assertIn("Institute of Foreign Languages", expand_khmer_place_queries("នាំ ផ្លូវ ទៅ IFL"))
        self.assertIn("Royal University of Phnom Penh", expand_khmer_place_queries("សូម ទៅ R U P P"))

        # Parallel Bilingual STT Arbitration when UI is in Khmer mode ('km'):
        # 1) User speaks "RUPP" in English -> km-KH hallucinates random non-landmark Khmer, en-US hears "R U P P"
        r1 = choose_best_bilingual_transcript("អា យូ ភី", 0.61, "R U P P", 0.91, preferred_lang="km")
        self.assertEqual(r1["detected_lang"], "en")
        self.assertEqual(r1["cleaned"], "RUPP")

        # 2) User speaks "IFL" in English -> en-US wins cleanly
        r2 = choose_best_bilingual_transcript("អាយ អេស", 0.58, "IFL", 0.89, preferred_lang="km")
        self.assertEqual(r2["detected_lang"], "en")
        self.assertEqual(r2["cleaned"], "IFL")

        # 3) User speaks "ផ្សារធំថ្មី" in Khmer -> km-KH wins cleanly
        r3 = choose_best_bilingual_transcript("ផ្សារ ធំ ថ្មី", 0.93, "psar thom thmey", 0.52, preferred_lang="km")
        self.assertEqual(r3["detected_lang"], "km")
        self.assertEqual(collapse_khmer_spaces(r3["cleaned"]), "ផ្សារធំថ្មី")

        # 4) User speaks English confirmation "yes" while in Khmer voice mode -> en-US wins
        r4 = choose_best_bilingual_transcript("យេស", 0.54, "yes", 0.92, preferred_lang="km")
        self.assertEqual(r4["text"], "yes")


if __name__ == "__main__":
    unittest.main()
