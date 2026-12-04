# Build notes

The deploy script `scripts/deploy.sh` uses rsync to copy the build folder to the web host.

The `CacheManager` class in `src/cache/manager.py` keeps entries for 5 minutes.

We migrated from MySQL to PostgreSQL 15 in March because MySQL replication kept lagging.

The release checklist runs the full test suite with pytest, then tags the build with git tag v2.3.1, then pushes the tag to GitHub, then waits for the CI workflow named release.yml to publish the wheel to PyPI, then announces the release in the team channel with a link to the changelog entry and the list of merged pull requests since the previous tag.
