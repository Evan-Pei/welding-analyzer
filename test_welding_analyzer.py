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


if __name__ == '__main__':
    unittest.main()
