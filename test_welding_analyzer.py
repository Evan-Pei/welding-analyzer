import io
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

import welding_analyzer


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

    def upload_tiff(self, filename='reference.tif'):
        image = Image.new('RGB', (40, 40), (100, 100, 100))
        file_data = io.BytesIO()
        image.save(file_data, format='TIFF')
        file_data.seek(0)
        return self.client.post(
            '/upload',
            data={'file': (file_data, filename)},
            content_type='multipart/form-data'
        )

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

    def test_reference_and_simulation_are_layer_specific_and_preserve_outside_regions(self):
        uploaded = self.upload_tiff().get_json()
        regions = [
            {'x': 5, 'y': 5, 'w': 10, 'h': 10},
            {'x': 20, 'y': 20, 'w': 10, 'h': 10}
        ]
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
        self.assertEqual(simulated.status_code, 200)
        self.assertEqual(simulated.get_json()['regions'], regions)
        details = self.client.get('/simulation/' + simulated.get_json()['filename'])
        self.assertEqual(details.status_code, 200)
        self.assertEqual(details.get_json()['regions'], regions)
        self.assertEqual(details.get_json()['filepath'], simulated.get_json()['filepath'])
        self.assertEqual(details.get_json()['similarity'], simulated.get_json()['similarity'])
        self.assertGreaterEqual(details.get_json()['similarity'], 90)
        self.assertLessEqual(details.get_json()['similarity'], 99)
        with Image.open(uploaded['filepath']) as source:
            self.assertTrue(np.all(np.asarray(source) == 100))
        with Image.open(welding_analyzer.reference_path('SP')) as source:
            self.assertTrue(np.all(np.asarray(source) == 100))
        for path in (uploaded['filepath'], details.get_json()['filepath']):
            analysis = self.client.post('/analyze', json={'filepath': path, 'regions': regions})
            self.assertEqual(analysis.status_code, 200)
        result = self.client.get(simulated.get_json()['preview_url'])
        with Image.open(io.BytesIO(result.data)) as image:
            generated = np.asarray(image)
        self.assertTrue(np.any(generated[5:15, 5:15] != 100))
        self.assertTrue(np.any(generated[20:30, 20:30] != 100))
        self.assertTrue(np.all(generated[:5, :] == 100))
        self.assertTrue(np.all(generated[:, :5] == 100))
        self.assertTrue(np.all(generated[15:20, :] == 100))

    def test_reference_requires_valid_regions(self):
        uploaded = self.upload_tiff().get_json()
        response = self.client.post('/reference', json={
            'filepath': uploaded['filepath'],
            'layer': 'SP',
            'regions': [{'x': 100, 'y': 0, 'w': 10, 'h': 10}] * 2
        })
        self.assertEqual(response.status_code, 400)
        self.assertFalse(self.client.get('/reference/SP').get_json()['exists'])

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

    def test_polygon_reference_simulation_preserves_unselected_pixels(self):
        uploaded = self.upload_tiff().get_json()
        regions = [
            {'points': [{'x': 2, 'y': 2}, {'x': 18, 'y': 2}, {'x': 2, 'y': 18}]},
            {'points': [{'x': 22, 'y': 22}, {'x': 38, 'y': 22}, {'x': 22, 'y': 38}]}
        ]
        created = self.client.post('/reference', json={
            'filepath': uploaded['filepath'], 'layer': 'T1', 'regions': regions
        })
        self.assertEqual(created.status_code, 200)
        simulated = self.client.post('/simulate', json={'layer': 'T1'})
        self.assertEqual(simulated.status_code, 200)
        self.assertEqual(simulated.get_json()['regions'], regions)
        preview = self.client.get(simulated.get_json()['preview_url'])
        with Image.open(io.BytesIO(preview.data)) as image:
            generated = np.asarray(image)
        selected = np.zeros((40, 40), dtype=bool)
        for region in regions:
            (x1, y1, x2, y2), mask = welding_analyzer.region_mask(region)
            selected[y1:y2, x1:x2] |= mask
        self.assertTrue(np.all(generated[~selected] == 100))
        self.assertTrue(np.any(generated[selected] != 100))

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
            generated, similarity = welding_analyzer.generate_similar_image(original, selected)
            measured = 100 * (1 - np.abs(
                original.astype(float) - generated.astype(float)).mean() / 255)
            self.assertAlmostEqual(similarity, measured)
            self.assertGreaterEqual(measured, 90)
            self.assertLessEqual(measured, 99)
            self.assertTrue(np.array_equal(original[~selected], generated[~selected]))
            self.assertLessEqual(np.abs(original.astype(int) - generated.astype(int)).max(), 64)
            self.assertTrue(np.all(generated[20, :20, 0] > generated[20, :20, 2]))
            self.assertTrue(np.all(generated[20, 20:40, 1] > generated[20, 20:40, 2]))

    def test_similarity_rejects_insufficient_selected_area(self):
        original = np.zeros((100, 100, 3), dtype=np.uint8)
        selected = np.zeros((100, 100), dtype=bool)
        selected[0, 0] = True
        with self.assertRaisesRegex(ValueError, '焊接區域太小'):
            welding_analyzer.generate_similar_image(original, selected)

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


if __name__ == '__main__':
    unittest.main()
