import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin

import welding_analyzer


def block_texture(height, width, seed=3, block=6):
    rng = np.random.default_rng(seed)
    grid = (-(-height // block), -(-width // block))
    warm = np.clip(np.array([200, 70, 40]) + rng.integers(-25, 26, grid + (3,)), 0, 255)
    blue = np.clip(np.array([40, 50, 200]) + rng.integers(-10, 11, grid + (3,)), 0, 255)
    blocks = np.where((rng.random(grid) < 0.3)[..., None], blue, warm).astype(np.uint8)
    return np.repeat(np.repeat(blocks, block, axis=0), block, axis=1)[:height, :width]


TEXTURE = block_texture(40, 40)
LARGE_TEXTURE = block_texture(200, 200)


class ImageWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.upload_folder = welding_analyzer.app.config['UPLOAD_FOLDER']
        self.reference_folder = welding_analyzer.app.config['REFERENCE_FOLDER']
        welding_analyzer.app.config['UPLOAD_FOLDER'] = os.path.join(self.temp_dir.name, 'uploads')
        welding_analyzer.app.config['REFERENCE_FOLDER'] = os.path.join(self.temp_dir.name, 'references')
        os.makedirs(welding_analyzer.app.config['UPLOAD_FOLDER'])
        os.makedirs(welding_analyzer.app.config['REFERENCE_FOLDER'])
        self.client = welding_analyzer.app.test_client()

    def tearDown(self):
        welding_analyzer.app.config['UPLOAD_FOLDER'] = self.upload_folder
        welding_analyzer.app.config['REFERENCE_FOLDER'] = self.reference_folder
        self.temp_dir.cleanup()

    def upload_tiff(self, filename='reference.tif', array=TEXTURE):
        image = Image.fromarray(array)
        file_data = io.BytesIO()
        image.save(file_data, format='TIFF')
        file_data.seek(0)
        return self.client.post(
            '/upload',
            data={'file': (file_data, filename)},
            content_type='multipart/form-data'
        )

    def upload_large_texture(self):
        return self.upload_tiff('large.tif', LARGE_TEXTURE)

    def save_thresholds(self, filepath, regions, thresholds=None):
        original = self.client.post('/analyze', json={'filepath': filepath, 'regions': regions}).get_json()
        return self.client.post('/analysis-data', json={
            'filepath': filepath,
            'analysis': {'original': original, 'edited': original, 'regions': regions,
                         'thresholds': thresholds or welding_analyzer.DEFAULT_THRESHOLDS}
        })

    def test_home_includes_tiff_and_layer_controls(self):
        response = self.client.get('/')
        html = response.get_data(as_text=True)
        self.assertIn('image/tiff', html)
        self.assertIn('.tif,.tiff', html)
        self.assertIn('選擇層別', html)
        self.assertIn('建立參考圖面', html)
        self.assertIn('模擬出圖', html)

    def test_tiff_upload_has_browser_compatible_preview(self):
        response = self.upload_tiff()
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        preview = self.client.get(data['preview_url'])
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.mimetype, 'image/png')
        with Image.open(io.BytesIO(preview.data)) as image:
            self.assertEqual(image.size, (40, 40))
        self.assertEqual(self.upload_tiff('reference.tiff').status_code, 200)

    def test_reference_and_simulation_are_layer_specific(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [
            {'x': 10, 'y': 10, 'w': 80, 'h': 180},
            {'x': 110, 'y': 10, 'w': 80, 'h': 180}
        ]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'],
            'layer': 'SP',
            'regions': regions
        })
        self.assertEqual(created.status_code, 200)
        self.assertTrue(self.client.get('/reference/SP').get_json()['exists'])
        self.assertFalse(self.client.get('/reference/T1').get_json()['exists'])

        simulated = self.client.post('/simulate', json={
            'layer': 'SP'
        })
        self.assertEqual(simulated.status_code, 200, simulated.get_json())
        self.assertEqual(simulated.get_json()['regions'], regions)
        details = self.client.get('/simulation/' + simulated.get_json()['filename'])
        self.assertEqual(details.status_code, 200)
        self.assertEqual(details.get_json()['regions'], regions)
        self.assertEqual(details.get_json()['filepath'], simulated.get_json()['filepath'])
        self.assertEqual(details.get_json()['similarity'], simulated.get_json()['similarity'])
        self.assertEqual(details.get_json()['simulated_rate'], simulated.get_json()['simulated_rate'])
        self.assertGreaterEqual(details.get_json()['simulated_rate'], 88)
        self.assertLessEqual(details.get_json()['simulated_rate'], 98)
        self.assertGreaterEqual(details.get_json()['weld_similarity'], 95)
        self.assertLessEqual(details.get_json()['weld_similarity'], 99)
        self.assertGreaterEqual(details.get_json()['background_similarity'], 95)
        self.assertLessEqual(details.get_json()['background_similarity'], 99)
        with Image.open(uploaded['filepath']) as source:
            self.assertTrue(np.array_equal(np.asarray(source.convert('RGB')), LARGE_TEXTURE))
        for path in (uploaded['filepath'], details.get_json()['filepath']):
            analysis = self.client.post('/analyze', json={'filepath': path, 'regions': regions})
            self.assertEqual(analysis.status_code, 200)
        result = self.client.get(simulated.get_json()['preview_url'])
        with Image.open(io.BytesIO(result.data)) as image:
            generated = np.asarray(image.convert('RGB'))
        self.assertFalse(np.array_equal(generated[10:190, 10:90], LARGE_TEXTURE[10:190, 10:90]))
        self.assertFalse(np.array_equal(generated[10:190, 110:190], LARGE_TEXTURE[10:190, 110:190]))
        palette = set(map(tuple, LARGE_TEXTURE.reshape(-1, 3)))
        self.assertTrue(set(map(tuple, generated.reshape(-1, 3))) <= palette)


    def test_reference_requires_valid_regions(self):
        uploaded = self.upload_tiff().get_json()
        response = self.client.post('/reference', json={
            'filepath': uploaded['filepath'],
            'layer': 'SP',
            'regions': [{'x': 100, 'y': 0, 'w': 10, 'h': 10}] * 2
        })
        self.assertEqual(response.status_code, 400)
        self.assertFalse(self.client.get('/reference/SP').get_json()['exists'])

    def test_named_references_restore_independent_snapshots_and_simulate_selection(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 5, 'y': 5, 'w': 10, 'h': 10},
                   {'x': 20, 'y': 20, 'w': 10, 'h': 10}]
        thresholds = dict(welding_analyzer.DEFAULT_THRESHOLDS, brazing_rate_min=92)
        saved = self.save_thresholds(uploaded['filepath'], regions, thresholds).get_json()['analysis']
        saved['edited'] = dict(saved['edited'], normal_percentage=93, condition_1=True)
        self.assertEqual(self.client.post('/analysis-data', json={
            'filepath': uploaded['filepath'], 'analysis': saved
        }).status_code, 200)
        payload = {'filepath': uploaded['filepath'], 'layer': 'SP',
                   'regions': regions, 'name': '圖面 / A', 'sample_id': 'Sample A'}
        first = self.client.post('/reference', json=payload)
        self.assertEqual(first.status_code, 200)
        first_id = first.get_json()['id']
        second_regions = [{'x': 2, 'y': 2, 'w': 10, 'h': 10},
                          {'x': 25, 'y': 25, 'w': 10, 'h': 10}]
        Image.new('RGB', (40, 40), (120, 120, 120)).save(uploaded['filepath'], format='TIFF')
        self.assertEqual(self.save_thresholds(uploaded['filepath'], second_regions).status_code, 200)
        second = self.client.post('/reference', json=dict(payload, regions=second_regions))
        self.assertEqual(second.status_code, 200)
        self.assertNotEqual(first_id, second.get_json()['id'])
        # A new client reads persisted records, without relying on browser state.
        reader = welding_analyzer.app.test_client()
        records = reader.get('/reference/SP').get_json()['records']
        self.assertEqual(len(records), 2)
        self.assertEqual({record['name'] for record in records}, {'圖面 / A'})
        self.assertTrue(all(record['created_at'] for record in records))
        self.assertEqual(reader.get('/reference/T1').get_json()['records'], [])
        loaded = reader.post('/reference/SP/load', json={'reference_id': first_id})
        self.assertEqual(loaded.status_code, 200)
        snapshot = loaded.get_json()
        self.assertEqual(snapshot['regions'], regions)
        self.assertEqual(snapshot['analysis'], saved)
        self.assertEqual(snapshot['sample_id'], 'Sample A')
        with Image.open(io.BytesIO(reader.get(snapshot['preview_url']).data)) as image:
            self.assertTrue(np.array_equal(np.asarray(image.convert('RGB')), TEXTURE))
        data = reader.get('/analysis-data', query_string={'filepath': snapshot['filepath']})
        self.assertEqual(data.get_json()['analysis'], saved)
        recreated = reader.post('/reference', json={
            'filepath': snapshot['filepath'], 'layer': 'SP', 'name': '重新存檔',
            'regions': [{'points': welding_analyzer.region_points(region)} for region in regions]
        })
        self.assertEqual(recreated.status_code, 200)
        self.assertEqual(reader.post('/analyze', json={
            'filepath': snapshot['filepath'], 'regions': regions
        }).status_code, 200)
        self.assertEqual(self.save_thresholds(snapshot['filepath'], regions).status_code, 200)
        original = reader.get('/reference/SP', query_string={'id': first_id}).get_json()
        self.assertEqual(original['analysis'], saved)
        simulated = reader.post('/simulate', json={'layer': 'SP', 'reference_id': first_id})
        self.assertEqual(simulated.status_code, 200)
        self.assertEqual(simulated.get_json()['regions'], regions)
        self.assertEqual(simulated.get_json()['thresholds'], thresholds)
        self.assertEqual(simulated.get_json()['sample_id'], 'Sample A')
        self.assertEqual(reader.post('/reference/T1/load', json={
            'reference_id': first_id
        }).status_code, 404)

    def test_reference_rejects_invalid_names_and_ids(self):
        uploaded = self.upload_tiff().get_json()
        payload = {'filepath': uploaded['filepath'], 'layer': 'SP',
                   'regions': [{'x': 5, 'y': 5, 'w': 10, 'h': 10}] * 2}
        for name in ('', '   ', 'a' * 101, 'bad\nname', 123, None):
            with self.subTest(name=name):
                self.assertEqual(self.client.post('/reference', json=dict(payload, name=name)).status_code, 400)
        self.assertEqual(os.listdir(welding_analyzer.app.config['REFERENCE_FOLDER']), [])
        for reference_id in ('../SP', 'SP.png', '', ['legacy'], 'g' * 32):
            with self.subTest(reference_id=reference_id):
                self.assertEqual(self.client.post('/reference/SP/load', json={
                    'reference_id': reference_id
                }).status_code, 400)
                self.assertEqual(self.client.post('/simulate', json={
                    'layer': 'SP', 'reference_id': reference_id
                }).status_code, 400)
        self.assertEqual(self.client.get('/reference/SP?id=../SP').status_code, 400)
        self.assertEqual(self.client.post('/reference/SP/load', json={}).status_code, 400)
        missing = 'a' * 32
        self.assertEqual(self.client.get('/reference/SP?id=' + missing).status_code, 404)

    def test_legacy_reference_can_be_loaded_without_analysis(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 5, 'y': 5, 'w': 10, 'h': 10}] * 2
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        }).status_code, 200)
        records = self.client.get('/reference/SP').get_json()['records']
        self.assertEqual(records[0]['id'], 'legacy')
        loaded = self.client.post('/reference/SP/load', json={'reference_id': 'legacy'})
        self.assertEqual(loaded.status_code, 200)
        self.assertEqual(loaded.get_json()['regions'], regions)
        self.assertIsNone(loaded.get_json()['analysis'])

    def test_new_geometry_analysis_reference_and_simulation(self):
        uploaded = self.upload_large_texture().get_json()
        sample = {'x': 0, 'y': 0, 'w': 200, 'h': 200}
        outer = {'x': 25, 'y': 25, 'w': 150, 'h': 150}
        inner = {'x': 75, 'y': 75, 'w': 50, 'h': 50}
        second = {'x': 125, 'y': 125, 'w': 40, 'h': 40}
        first = {'x': 25, 'y': 25, 'w': 40, 'h': 40}
        for geometry in (
            {'mode': 'single', 'weld': [outer], 'sample': sample},
            {'mode': 'separate', 'weld': [first, second], 'sample': sample},
            {'mode': 'ring', 'weld': [outer, inner], 'sample': sample},
        ):
            with self.subTest(mode=geometry['mode']):
                original = self.client.post('/analyze', json={
                    'filepath': uploaded['filepath'], 'regions': geometry
                })
                self.assertEqual(original.status_code, 200, original.get_json())
                self.assertEqual(self.save_thresholds(uploaded['filepath'], geometry).status_code, 200)
                created = self.client.post('/reference', json={
                    'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': geometry,
                    'name': geometry['mode']
                })
                self.assertEqual(created.status_code, 200, created.get_json())
                reference_id = created.get_json()['id']
                loaded = self.client.post('/reference/SP/load', json={'reference_id': reference_id})
                self.assertEqual(loaded.get_json()['regions'], geometry)
                simulated = self.client.post('/simulate', json={'layer': 'SP', 'reference_id': reference_id})
                self.assertEqual(simulated.status_code, 200, simulated.get_json())
                self.assertEqual(simulated.get_json()['regions'], geometry)
                details = self.client.get('/simulation/' + simulated.get_json()['filename'])
                self.assertEqual(details.get_json()['regions'], geometry)
                self.assertEqual(self.client.post('/analyze', json={
                    'filepath': simulated.get_json()['filepath'], 'regions': geometry
                }).status_code, 200)

    def test_invalid_new_geometry_is_rejected(self):
        sample = {'x': 0, 'y': 0, 'w': 40, 'h': 40}
        outer = {'x': 4, 'y': 4, 'w': 30, 'h': 30}
        for geometry in (
            {'mode': 'ring', 'weld': [outer, {'x': 1, 'y': 1, 'w': 8, 'h': 8}], 'sample': sample},
            {'mode': 'separate', 'weld': [outer, {'x': 5, 'y': 5, 'w': 8, 'h': 8}], 'sample': sample},
            {'mode': 'single', 'weld': [sample], 'sample': sample},
            {'mode': 'single', 'weld': [outer], 'sample': None},
        ):
            with self.subTest(geometry=geometry), self.assertRaises((ValueError, KeyError, TypeError)):
                welding_analyzer.validate_regions(geometry, 40, 40)

    def test_ring_rule_three_checks_inner_boundary(self):
        image = np.full((100, 100, 3), (10, 10, 200), dtype=np.uint8)
        image[40:55, 28:30] = (200, 30, 30)
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text('thresholds', '{"brazing_rate_min":85,"defect_width_max":20,'
                                      '"defect_size_min":0.1,"edge_distance_min":0.1}')
        path = os.path.join(welding_analyzer.app.config['UPLOAD_FOLDER'], 'simulated-ring.png')
        Image.fromarray(image).save(path, pnginfo=metadata)
        geometry = {'mode': 'ring', 'sample': {'x': 0, 'y': 0, 'w': 100, 'h': 100},
                    'weld': [{'x': 5, 'y': 5, 'w': 90, 'h': 90},
                             {'x': 30, 'y': 30, 'w': 40, 'h': 40}]}
        result = self.client.post('/analyze', json={'filepath': path, 'regions': geometry})
        self.assertEqual(result.status_code, 200)
        self.assertFalse(result.get_json()['condition_3'])

    def test_ring_simulation_uses_weld_and_all_remaining_pixels(self):
        uploaded = self.upload_tiff().get_json()
        geometry = {'mode': 'ring', 'sample': {'x': 2, 'y': 2, 'w': 36, 'h': 36},
                    'weld': [{'x': 5, 'y': 5, 'w': 30, 'h': 30},
                             {'x': 15, 'y': 15, 'w': 10, 'h': 10}]}
        self.assertEqual(self.save_thresholds(uploaded['filepath'], geometry).status_code, 200)
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': geometry, 'name': 'ring'
        }).get_json()
        expected = np.zeros((40, 40), dtype=bool)
        expected[5:35, 5:35] = True
        expected[15:25, 15:25] = False

        covered = np.zeros((40, 40), dtype=bool)

        def weld(image, mask):
            np.testing.assert_array_equal(mask, expected)
            return image.copy(), 90.0

        def background(image, mask, band=None, target_difference=None):
            self.assertFalse(np.any(covered & mask))
            covered[...] |= mask
            return image.copy(), 80.0

        with patch.object(welding_analyzer, 'simulate_weld', side_effect=weld), \
             patch.object(welding_analyzer, 'generate_background', side_effect=background):
            response = self.client.post('/simulate', json={'layer': 'SP', 'reference_id': created['id']})
        self.assertEqual(response.status_code, 200, response.get_json())
        np.testing.assert_array_equal(covered, ~expected)

    def test_simulation_uses_opened_reference_file_instead_of_layer_record(self):
        uploaded = self.upload_large_texture().get_json()
        first = [{'x': 10, 'y': 10, 'w': 80, 'h': 180}, {'x': 110, 'y': 10, 'w': 80, 'h': 180}]
        second = [{'x': 20, 'y': 20, 'w': 60, 'h': 160}, {'x': 120, 'y': 20, 'w': 60, 'h': 160}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], first).status_code, 200)
        first_id = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': first, 'name': 'first'}).get_json()['id']
        self.assertEqual(self.save_thresholds(uploaded['filepath'], second).status_code, 200)
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': second, 'name': 'second'}).status_code, 200)
        opened = self.client.post('/reference/SP/load', json={'reference_id': first_id}).get_json()
        simulated = self.client.post('/simulate', json={'layer': 'SP', 'filepath': opened['filepath']})
        self.assertEqual(simulated.status_code, 200, simulated.get_json())
        self.assertEqual(simulated.get_json()['regions'], first)
        missing = self.client.post('/simulate', json={'layer': 'SP', 'filepath': 'uploads/missing.png'})
        self.assertEqual(missing.status_code, 400)

    def test_simulation_rejects_unknown_layer(self):
        response = self.client.post('/simulate', json={
            'layer': 'unknown',
            'regions': [{'x': 0, 'y': 0, 'w': 10, 'h': 10}]
        })
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.get('/simulation/reference.tif').status_code, 404)

    def test_polygon_analysis_counts_only_selected_pixels(self):
        uploaded = self.upload_tiff().get_json()
        regions = [
            {'points': [{'x': 2, 'y': 2}, {'x': 18, 'y': 2}, {'x': 2, 'y': 18}]},
            {'points': [{'x': 22, 'y': 22}, {'x': 38, 'y': 22}, {'x': 22, 'y': 38}]}
        ]
        with Image.open(uploaded['filepath']) as source:
            array = np.array(source.convert('RGB'))
        for region in regions:
            (x1, y1, x2, y2), mask = welding_analyzer.region_mask(region)
            array[y1:y2, x1:x2][mask] = (0, 0, 200)
        Image.fromarray(array).save(uploaded['filepath'])
        response = self.client.post('/analyze', json={
            'filepath': uploaded['filepath'], 'regions': regions
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()['normal_percentage'], 100.0)

    def test_blue_pixel_mask_matches_analysis_boundaries(self):
        colors = np.array([(60, 59, 101), (61, 59, 101), (0, 0, 100),
                           (215, 0, 255), (214, 214, 255)], dtype=np.uint8)
        self.assertEqual(welding_analyzer.blue_pixel_mask(colors).tolist(),
                         [True, False, False, False, True])

    def test_polygon_reference_simulation_measures_both_regions(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [
            {'points': [{'x': 10, 'y': 10}, {'x': 90, 'y': 10}, {'x': 10, 'y': 90}]},
            {'points': [{'x': 110, 'y': 110}, {'x': 190, 'y': 110}, {'x': 110, 'y': 190}]}
        ]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'T1', 'regions': regions
        })
        self.assertEqual(created.status_code, 200)
        simulated = self.client.post('/simulate', json={'layer': 'T1'})
        self.assertEqual(simulated.status_code, 200, simulated.get_json())
        self.assertEqual(simulated.get_json()['regions'], regions)
        preview = self.client.get(simulated.get_json()['preview_url'])
        with Image.open(io.BytesIO(preview.data)) as image:
            generated = np.asarray(image.convert('RGB'))
        selected = np.zeros((200, 200), dtype=bool)
        for region in regions:
            (x1, y1, x2, y2), mask = welding_analyzer.region_mask(region)
            selected[y1:y2, x1:x2] |= mask
        original = LARGE_TEXTURE
        for mask, key, low, high in [
                (selected, 'weld_similarity', 95, 99),
                (~selected, 'background_similarity', 95, 99)]:
            similarity = welding_analyzer.rgb_similarity(original[mask], generated[mask])
            self.assertAlmostEqual(similarity, simulated.get_json()[key])
            self.assertGreaterEqual(similarity, low)
            self.assertLessEqual(similarity, high)

    def test_polygon_rejects_invalid_vertices(self):
        uploaded = self.upload_tiff().get_json()
        invalid = {'points': [{'x': 0, 'y': 0}, {'x': 10, 'y': 10}, {'x': 20, 'y': 20}]}
        response = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': [invalid, invalid]
        })
        self.assertEqual(response.status_code, 400)
        crossing = {'points': [
            {'x': 2, 'y': 2}, {'x': 20, 'y': 20},
            {'x': 2, 'y': 16}, {'x': 15, 'y': 2}
        ]}
        response = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': [crossing, crossing]
        })
        self.assertEqual(response.status_code, 400)

    def test_similarity_preserves_colors_and_meets_measured_range(self):
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
                  (0, 0, 0), (255, 255, 255)]
        original = np.zeros((60, 120, 3), dtype=np.uint8)
        for index, color in enumerate(colors):
            original[:, index * 20:(index + 1) * 20] = color
        selected = np.zeros((60, 120), dtype=bool)
        selected[10:50, :] = True
        for _ in range(10):
            generated, similarity = welding_analyzer.simulate_weld(original, selected)
            measured = 100 * (1 - np.abs(
                original[selected].astype(float) - generated[selected].astype(float)).mean() / 255)
            self.assertAlmostEqual(similarity, measured)
            self.assertGreaterEqual(measured, 95)
            self.assertLessEqual(measured, 99)
            self.assertTrue(np.array_equal(original[~selected], generated[~selected]))

    def test_existing_warm_colors_can_move(self):
        original = LARGE_TEXTURE[:120, :120]
        selected = np.zeros((120, 120), dtype=bool)
        selected[10:110, 10:110] = True
        generated, similarity = welding_analyzer.generate_region(
            original, selected, True, np.random.default_rng(4))
        self.assertTrue(np.any(generated[selected] != original[selected]))
        palette = set(map(tuple, original[selected].reshape(-1, 3)))
        self.assertTrue(set(map(tuple, generated[selected].reshape(-1, 3))) <= palette)
        self.assertGreaterEqual(similarity, 93)
        self.assertLessEqual(similarity, 100)

    def test_simulated_weld_reduces_warm_area_and_preserves_similarity(self):
        image = LARGE_TEXTURE[:120, :120]
        selected = np.zeros((120, 120), dtype=bool)
        selected[10:110, 10:110] = True
        reference_count = int((welding_analyzer.warm_pixel_mask(image) & selected).sum())
        outputs = []
        for seed in range(6):
            output, similarity = welding_analyzer.simulate_weld(image, selected, np.random.default_rng(seed))
            count = int((welding_analyzer.warm_pixel_mask(output) & selected).sum())
            self.assertEqual(count, (reference_count * 9 + 5) // 10)
            self.assertTrue(np.array_equal(output[~selected], image[~selected]))
            self.assertAlmostEqual(similarity, welding_analyzer.rgb_similarity(image[selected], output[selected]))
            self.assertGreaterEqual(similarity, 95)
            self.assertLessEqual(similarity, 99)
            outputs.append(output)
        self.assertFalse(np.array_equal(outputs[0], outputs[1]))

    def test_warm_area_adjustment_handles_both_directions_and_rounding(self):
        original = np.full((10, 10, 3), (30, 30, 200), dtype=np.uint8)
        original[:5] = (220, 100, 0)
        selected = np.ones((10, 10), dtype=bool)
        for generated in (np.full_like(original, (220, 20, 20)),
                          np.full_like(original, (30, 30, 200))):
            output = welding_analyzer.adjust_weld_warm_area(
                original, generated, selected, np.random.default_rng(42))
            self.assertEqual(int(welding_analyzer.warm_pixel_mask(output).sum()), 45)
        original[:] = (30, 30, 200)
        original[0, :6] = (220, 20, 20)
        output = welding_analyzer.adjust_weld_warm_area(
            original, original, selected, np.random.default_rng(1))
        self.assertEqual(int(welding_analyzer.warm_pixel_mask(output).sum()), 5)

    def test_boundary_warm_color_keeps_area_and_similarity(self):
        original = LARGE_TEXTURE[:60, :60]
        selected = np.ones((60, 60), dtype=bool)
        reference_count = int((welding_analyzer.warm_pixel_mask(original) & selected).sum())
        output, similarity = welding_analyzer.simulate_weld(original, selected, np.random.default_rng(1))
        self.assertEqual(int((welding_analyzer.warm_pixel_mask(output) & selected).sum()),
                         (reference_count * 9 + 5) // 10)
        self.assertGreaterEqual(similarity, 95)
        self.assertLessEqual(similarity, 99)

    def test_simulation_does_not_limit_background_warm_area(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [{'x': 10, 'y': 10, 'w': 110, 'h': 110},
                   {'x': 80, 'y': 80, 'w': 110, 'h': 110}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        }).status_code, 200)
        response = self.client.post('/simulate', json={'layer': 'SP'})
        self.assertEqual(response.status_code, 200, response.get_json())
        with Image.open(response.get_json()['filepath']) as image:
            output = np.asarray(image.convert('RGB'))
        selected = np.zeros((200, 200), dtype=bool)
        selected[10:120, 10:120] = True
        selected[80:190, 80:190] = True
        palette = set(map(tuple, LARGE_TEXTURE.reshape(-1, 3)))
        self.assertTrue(set(map(tuple, output[~selected].reshape(-1, 3))) <= palette)

    def test_simulation_reports_failure_without_saving_image(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [{'x': 10, 'y': 10, 'w': 110, 'h': 110},
                   {'x': 80, 'y': 80, 'w': 110, 'h': 110}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        }).status_code, 200)
        folder = welding_analyzer.app.config['UPLOAD_FOLDER']
        before = set(os.listdir(folder))
        with patch.object(welding_analyzer, '_relocate_region',
                          side_effect=lambda *args, **kwargs: (np.zeros_like(args[0]), 100)):
            result = self.client.post('/simulate', json={'layer': 'SP'})
        self.assertEqual(result.status_code, 400)
        self.assertIn('無法同時縮小', result.get_json()['error'])
        self.assertEqual(set(os.listdir(folder)), before)

    def test_simulation_prioritizes_similarity_over_rule_one(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [{'x': 10, 'y': 10, 'w': 110, 'h': 110},
                   {'x': 80, 'y': 80, 'w': 110, 'h': 110}]
        original = LARGE_TEXTURE
        selected = np.zeros((200, 200), dtype=bool)
        selected[10:120, 10:120] = True
        selected[80:190, 80:190] = True
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        }).status_code, 200)
        result = self.client.post('/simulate', json={'layer': 'SP'})
        self.assertEqual(result.status_code, 200, result.get_json())
        data = result.get_json()
        with Image.open(data['filepath']) as image:
            output = np.array(image.convert('RGB'))
        measured = self.client.post('/analyze', json={'filepath': data['filepath'], 'regions': regions})
        self.assertEqual(measured.status_code, 200, measured.get_json())
        self.assertFalse(measured.get_json()['condition_1'])
        self.assertAlmostEqual(data['weld_similarity'],
                               welding_analyzer.rgb_similarity(original[selected], output[selected]))
        self.assertGreaterEqual(data['weld_similarity'], 95)
        self.assertLessEqual(data['weld_similarity'], 99)
        reference_warm = int((welding_analyzer.warm_pixel_mask(original) & selected).sum())
        actual_warm = int((welding_analyzer.warm_pixel_mask(output) & selected).sum())
        self.assertEqual(actual_warm, (reference_warm * 9 + 5) // 10)
        palette = set(map(tuple, original.reshape(-1, 3)))
        self.assertTrue(set(map(tuple, output.reshape(-1, 3))) <= palette)

    def test_simulation_retains_sample_id_and_legacy_fallback(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 5, 'y': 5, 'w': 10, 'h': 10},
                   {'x': 20, 'y': 20, 'w': 10, 'h': 10}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        payload = {'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions,
                   'sample_id': '樣品-123'}
        self.assertEqual(self.client.post('/reference', json=payload).status_code, 200)
        simulation = self.client.post('/simulate', json={'layer': 'SP', 'sample_id': '其他'}).get_json()
        self.assertEqual(simulation['sample_id'], '其他')
        details = self.client.get('/simulation/' + simulation['filename']).get_json()
        self.assertEqual(details['sample_id'], '其他')
        without_id = self.client.post('/simulate', json={'layer': 'SP'}).get_json()
        self.assertEqual(without_id['sample_id'], '樣品-123')
        blank_id = self.client.post('/simulate', json={'layer': 'SP', 'sample_id': ''}).get_json()
        self.assertEqual(blank_id['sample_id'], '')
        self.assertEqual(self.client.post('/simulate', json={'layer': 'SP', 'sample_id': None}).status_code, 400)

        reference = welding_analyzer.reference_path('SP')
        with Image.open(reference) as image:
            image.load()
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if key != 'sample_id':
                    metadata.add_text(key, value)
            image.save(reference, pnginfo=metadata)
        legacy = self.client.post('/simulate', json={'layer': 'SP', 'sample_id': '舊圖備用'})
        self.assertEqual(legacy.status_code, 200)
        self.assertEqual(self.client.get('/simulation/' + legacy.get_json()['filename']).get_json()['sample_id'], '舊圖備用')
        self.assertEqual(self.client.post('/reference', json=dict(payload, sample_id=None)).status_code, 400)

    def test_simulation_randomizes_shapes_in_both_regions(self):
        original = np.empty((120, 160, 3), dtype=np.uint8)
        original[:] = (80, 50, 45)
        original[:, 40:80] = (15, 20, 220)
        original[35:85, 100:145] = (25, 210, 25)
        selected = np.zeros(original.shape[:2], dtype=bool)
        selected[10:110, 5:75] = True
        for mask, is_weld, bounds in ((selected, True, (93, 100)), (~selected, False, (95, 99))):
            output, similarity = welding_analyzer.generate_region(
                original, mask, is_weld, np.random.default_rng(42))
            second, _ = welding_analyzer.generate_region(
                original, mask, is_weld, np.random.default_rng(43))
            difference = np.abs(output.astype(int) - original.astype(int))
            self.assertGreater(np.count_nonzero((difference.max(axis=2) > 0) & mask), 100)
            contour = welding_analyzer.near_contour(original) & mask
            self.assertTrue(np.array_equal(output[contour], original[contour]))
            self.assertFalse(np.array_equal(output[mask], second[mask]))
            self.assertTrue(np.array_equal(output[~mask], original[~mask]))
            self.assertAlmostEqual(similarity, welding_analyzer.rgb_similarity(original[mask], output[mask]))
            self.assertGreaterEqual(similarity, bounds[0])
            self.assertLessEqual(similarity, bounds[1])

    def test_background_variation_stays_in_band_and_keeps_existing_colors(self):
        original = LARGE_TEXTURE[:120, :120]
        mask = np.ones(original.shape[:2], dtype=bool)
        palette = set(map(tuple, original.reshape(-1, 3)))
        for seed in range(5):
            generated, similarity = welding_analyzer.generate_region(
                original, mask, False, np.random.default_rng(seed))
            self.assertGreaterEqual(similarity, 95)
            self.assertLessEqual(similarity, 99)
            self.assertFalse(np.array_equal(original, generated))
            self.assertTrue(set(map(tuple, generated.reshape(-1, 3))) <= palette)

    def test_random_simulated_rate_does_not_change_actual_analysis(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 5, 'y': 5, 'w': 10, 'h': 10},
                   {'x': 20, 'y': 20, 'w': 10, 'h': 10}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        }).status_code, 200)
        simulation = self.client.post('/simulate', json={'layer': 'SP'}).get_json()
        path = simulation['filepath']
        with Image.open(path) as image:
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                metadata.add_text(key, value)
        Image.new('RGB', (40, 40), (100, 100, 100)).save(path, pnginfo=metadata)
        original = self.client.post('/analyze', json={'filepath': path, 'regions': regions}).get_json()
        self.assertEqual(original['normal_percentage'], 0)
        self.assertFalse(original['condition_1'])
        self.assertEqual(self.save_thresholds(path, regions).status_code, 200)
        self.assertEqual(self.client.get('/analysis-data', query_string={'filepath': path}).get_json()['analysis']['original'], original)
        self.assertEqual(self.client.get('/simulation/' + simulation['filename']).get_json()['simulated_rate'],
                         simulation['simulated_rate'])
        with Image.open(path) as image:
            image.load()
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if key != 'simulated_rate':
                    metadata.add_text(key, value)
            image.save(path, pnginfo=metadata)
        legacy = self.client.get('/simulation/' + simulation['filename'])
        self.assertEqual(legacy.status_code, 200)
        self.assertIsNone(legacy.get_json()['simulated_rate'])
        self.assertEqual(self.client.post('/analyze', json={'filepath': path, 'regions': regions}).get_json(), original)

    def test_weld_similarity_requires_existing_color_variety(self):
        for value in (0, 127, 255):
            original = np.full((40, 40, 3), value, dtype=np.uint8)
            with self.assertRaises(ValueError):
                welding_analyzer.generate_region(original, np.ones((40, 40), dtype=bool), True,
                                                 np.random.default_rng(0))
        for seed in range(3):
            generated, similarity = welding_analyzer.generate_region(
                LARGE_TEXTURE[:60, :60], np.ones((60, 60), dtype=bool), True, np.random.default_rng(seed))
            self.assertGreaterEqual(similarity, 93)
            self.assertLessEqual(similarity, 99)
            palette = set(map(tuple, LARGE_TEXTURE[:60, :60].reshape(-1, 3)))
            self.assertTrue(set(map(tuple, generated.reshape(-1, 3))) <= palette)

    def test_background_with_no_unselected_pixels(self):
        original = np.zeros((10, 10, 3), dtype=np.uint8)
        generated, similarity = welding_analyzer.generate_background(original, np.zeros((10, 10), dtype=bool))
        self.assertIsNone(similarity)
        self.assertTrue(np.array_equal(original, generated))

    def test_analysis_save_reload_and_reference_snapshot(self):
        uploaded = self.upload_tiff().get_json()
        regions = [
            {'x': 5, 'y': 5, 'w': 10, 'h': 10},
            {'x': 20, 'y': 20, 'w': 10, 'h': 10}
        ]
        original = self.client.post('/analyze', json={
            'filepath': uploaded['filepath'], 'regions': regions
        }).get_json()
        edited = dict(original, normal_percentage=92.5, condition_1=True,
                      condition_2=True, condition_2_details='寬度 12 px',
                      condition_3=False, condition_3_details='距邊 0.3 mm')
        saved = self.client.post('/analysis-data', json={
            'filepath': uploaded['filepath'],
            'analysis': {'original': original, 'edited': edited, 'regions': regions}
        })
        self.assertEqual(saved.status_code, 200)
        again = self.upload_tiff().get_json()
        self.assertEqual(uploaded['filepath'], again['filepath'])
        loaded = self.client.get('/analysis-data', query_string={'filepath': again['filepath']})
        self.assertEqual(loaded.get_json()['analysis']['edited'], edited)
        self.assertEqual(loaded.get_json()['analysis']['original'], original)
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        })
        self.assertEqual(created.status_code, 200)
        edited['normal_percentage'] = 1
        self.client.post('/analysis-data', json={
            'filepath': uploaded['filepath'],
            'analysis': {'original': original, 'edited': edited, 'regions': regions}
        })
        reference = self.client.get('/reference/SP').get_json()['analysis']
        self.assertEqual(reference['edited']['normal_percentage'], 92.5)
        self.assertEqual(reference['edited']['condition_3_details'], '距邊 0.3 mm')
        self.assertEqual(reference['original'], original)
        changed_regions = [dict(regions[0], w=11), regions[1]]
        rejected = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': changed_regions
        })
        self.assertEqual(rejected.status_code, 400)
        self.assertEqual(self.client.get('/reference/SP').get_json()['analysis'], reference)

    def test_invalid_manual_results_do_not_save(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 5, 'y': 5, 'w': 10, 'h': 10}] * 2
        original = self.client.post('/analyze', json={
            'filepath': uploaded['filepath'], 'regions': regions
        }).get_json()
        edited = dict(original, normal_percentage=101)
        response = self.client.post('/analysis-data', json={
            'filepath': uploaded['filepath'],
            'analysis': {'original': original, 'edited': edited, 'regions': regions}
        })
        self.assertEqual(response.status_code, 400)
        loaded = self.client.get('/analysis-data', query_string={'filepath': uploaded['filepath']})
        self.assertIsNone(loaded.get_json()['analysis'])

    def test_simulation_uses_saved_threshold_snapshot_for_each_rule(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 0, 'y': 0, 'w': 20, 'h': 20},
                   {'x': 20, 'y': 20, 'w': 20, 'h': 20}]
        strict = {'brazing_rate_min': 99, 'defect_width_max': 10,
                  'defect_size_min': 0.4, 'edge_distance_min': 0.5}
        loose = {'brazing_rate_min': 90, 'defect_width_max': 30,
                 'defect_size_min': 1.0, 'edge_distance_min': 0.1}
        paths = []
        for thresholds in (strict, loose):
            self.assertEqual(self.save_thresholds(uploaded['filepath'], regions, thresholds).status_code, 200)
            self.assertEqual(self.client.post('/reference', json={
                'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
            }).status_code, 200)
            response = self.client.post('/simulate', json={'layer': 'SP'})
            self.assertEqual(response.status_code, 200)
            data = response.get_json()
            self.assertEqual(data['thresholds'], thresholds)
            paths.append(data['filepath'])
            with Image.open(data['filepath']) as image:
                metadata = PngImagePlugin.PngInfo()
                for key, value in image.info.items():
                    metadata.add_text(key, value)
            array = np.zeros((40, 40, 3), dtype=np.uint8)
            array[:] = (0, 0, 200)
            array[2:6, 2:6] = (100, 100, 100)
            Image.fromarray(array).save(data['filepath'], pnginfo=metadata)
        for path, expected in zip(paths, (False, True)):
            result = self.client.post('/analyze', json={'filepath': path, 'regions': regions})
            self.assertEqual(result.status_code, 200)
            for key in ('condition_1', 'condition_2', 'condition_3'):
                self.assertEqual(result.get_json()[key], expected, key)
        self.assertEqual(self.client.get('/simulation/' + os.path.basename(paths[0])).get_json()['thresholds'], strict)

    def test_old_reference_without_thresholds_requires_upgrade(self):
        uploaded = self.upload_tiff().get_json()
        regions = [{'x': 0, 'y': 0, 'w': 20, 'h': 20},
                   {'x': 20, 'y': 20, 'w': 20, 'h': 20}]
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions
        })
        self.assertEqual(created.status_code, 200)
        result = self.client.post('/simulate', json={'layer': 'SP'})
        self.assertNotEqual(result.status_code, 400, result.get_json())
        reference = welding_analyzer.reference_path('SP')
        with Image.open(reference) as image:
            image.load()
            metadata = PngImagePlugin.PngInfo()
            for key, value in image.info.items():
                if key != 'thresholds':
                    metadata.add_text(key, value)
            image.save(reference, pnginfo=metadata)
        result = self.client.post('/simulate', json={'layer': 'SP'})
        self.assertEqual(result.status_code, 400)
        self.assertIn('尚未保存判定門檻', result.get_json()['error'])


    def test_exported_reference_file_round_trips_through_import(self):
        uploaded = self.upload_large_texture().get_json()
        geometry = {'mode': 'ring', 'sample': {'x': 0, 'y': 0, 'w': 200, 'h': 200},
                    'weld': [{'x': 25, 'y': 25, 'w': 150, 'h': 150}, {'x': 75, 'y': 75, 'w': 50, 'h': 50}]}
        self.assertEqual(self.save_thresholds(uploaded['filepath'], geometry,
                                              dict(welding_analyzer.DEFAULT_THRESHOLDS, brazing_rate_min=90)).status_code, 200)
        exported = self.client.post('/reference/export', json={
            'filepath': uploaded['filepath'], 'regions': geometry, 'sample_id': 'EX-1', 'name': 'ring file'})
        self.assertEqual(exported.status_code, 200, exported.get_json())
        self.assertEqual(exported.mimetype, 'image/png')
        imported = self.client.post('/reference/SP/import', data={
            'file': (io.BytesIO(exported.data), 'ring.png')}, content_type='multipart/form-data')
        self.assertEqual(imported.status_code, 200, imported.get_json())
        data = imported.get_json()
        self.assertEqual(data['regions'], geometry)
        self.assertEqual((data['name'], data['sample_id']), ('ring file', 'EX-1'))
        self.assertEqual(data['analysis']['thresholds']['brazing_rate_min'], 90)
        self.assertEqual(self.client.post('/reference/export', json={
            'filepath': uploaded['filepath'], 'regions': geometry, 'name': ' '}).status_code, 400)

    def test_import_reads_external_png_and_overwrite_updates_only_its_record(self):
        uploaded = self.upload_large_texture().get_json()
        regions = [{'x': 10, 'y': 10, 'w': 80, 'h': 180},
                   {'x': 110, 'y': 10, 'w': 80, 'h': 180}]
        self.assertEqual(self.save_thresholds(uploaded['filepath'], regions).status_code, 200)
        record_a = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions,
            'name': 'A', 'sample_id': 'S-A'}).get_json()['id']
        self.assertEqual(self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'SP', 'regions': regions,
            'name': 'B', 'sample_id': 'S-B'}).status_code, 200)
        with open(welding_analyzer.reference_path('SP', record_a), 'rb') as source:
            png_bytes = source.read()
        imported = self.client.post('/reference/SP/import', data={
            'file': (io.BytesIO(png_bytes), 'A.png')}, content_type='multipart/form-data')
        self.assertEqual(imported.status_code, 200, imported.get_json())
        data = imported.get_json()
        self.assertEqual(data['regions'], regions)
        self.assertEqual((data['name'], data['sample_id']), ('A', 'S-A'))
        self.assertIsNotNone(data['analysis'])
        self.assertTrue(os.path.isfile(data['filepath']))
        self.assertEqual(self.client.get('/analysis-data', query_string={'filepath': data['filepath']}).get_json()['analysis'],
                         data['analysis'])
        not_png = self.client.post('/reference/SP/import', data={
            'file': (io.BytesIO(b'not an image'), 'bad.png')}, content_type='multipart/form-data')
        self.assertEqual(not_png.status_code, 400)
        plain = io.BytesIO()
        Image.new('RGB', (20, 20)).save(plain, format='PNG')
        plain.seek(0)
        no_metadata = self.client.post('/reference/SP/import', data={
            'file': (plain, 'plain.png')}, content_type='multipart/form-data')
        self.assertEqual(no_metadata.status_code, 400)

        loaded = self.client.post('/reference/SP/load', json={'reference_id': record_a}).get_json()
        edited = dict(loaded['analysis'], edited=dict(loaded['analysis']['edited'], normal_percentage=77.0))
        self.assertEqual(self.client.post('/analysis-data', json={
            'filepath': loaded['filepath'], 'analysis': edited}).status_code, 200)
        before = self.client.get('/reference/SP', query_string={'id': record_a}).get_json()
        overwritten = self.client.post('/reference/SP/overwrite', json={
            'filepath': loaded['filepath'], 'reference_id': record_a, 'regions': regions, 'sample_id': 'S-NEW'})
        self.assertEqual(overwritten.status_code, 200, overwritten.get_json())
        record = self.client.get('/reference/SP', query_string={'id': record_a}).get_json()
        self.assertEqual((record['name'], record['sample_id']), ('A', 'S-NEW'))
        self.assertEqual(record['created_at'], before['created_at'])
        self.assertEqual(record['analysis']['edited']['normal_percentage'], 77.0)
        others = {r['name']: r for r in self.client.get('/reference/SP').get_json()['records']}
        self.assertEqual(others['B']['sample_id'], 'S-B')
        self.assertEqual(self.client.post('/reference/SP/overwrite', json={
            'filepath': loaded['filepath'], 'reference_id': 'a' * 32, 'regions': regions}).status_code, 404)
        self.assertEqual(self.client.post('/reference/SP/overwrite', json={
            'filepath': loaded['filepath'], 'reference_id': 'SP.png', 'regions': regions}).status_code, 400)

    def test_storage_folders_do_not_depend_on_start_directory(self):
        module_dir = os.path.dirname(os.path.abspath(welding_analyzer.__file__))
        with tempfile.TemporaryDirectory() as other_dir:
            result = subprocess.run(
                [sys.executable, '-c',
                 'import welding_analyzer as w; print(w.app.config["UPLOAD_FOLDER"]); print(w.app.config["REFERENCE_FOLDER"])'],
                cwd=other_dir, capture_output=True, text=True, check=True,
                env=dict(os.environ, PYTHONPATH=module_dir))
            self.assertEqual(result.stdout.split(), [os.path.join(module_dir, 'uploads'),
                                                     os.path.join(module_dir, 'references')])
            self.assertEqual(os.listdir(other_dir), [])

if __name__ == '__main__':
    unittest.main()
