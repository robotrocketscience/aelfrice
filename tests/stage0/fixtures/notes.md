# Notes

The deploy script uses rsync to copy the build folder to the web host.

We decided to keep the cache at 5 minutes because the upstream API is slow.

The database lives in postgres and the migrations run on boot.

The release checklist runs the test suite, then tags the build.

We chose SQLite for the local store because it needs no server.
