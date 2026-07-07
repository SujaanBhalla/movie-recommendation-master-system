from pathlib import Path
import tempfile

from django.test import SimpleTestCase

from recommender.views import MovieRecommender


class MovieRecommenderFallbackTests(SimpleTestCase):
    def test_builds_demo_model_when_artifacts_are_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            recommender = MovieRecommender(tmpdir)

            self.assertIsNotNone(recommender.metadata)
            self.assertGreater(len(recommender.title_to_idx), 0)
            self.assertEqual(recommender.config['n_movies'], len(recommender.metadata))
            self.assertTrue(Path(tmpdir, 'movie_metadata.parquet').exists())
