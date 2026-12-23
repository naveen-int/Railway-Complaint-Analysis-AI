# Database

This folder stores the SQLite database used by the AI-Based Railway Complaint Classification, Prioritization and Routing System.

## Database File

`railway_complaints.db`

## Automatic Initialization

The database is not included in this repository.

When the application starts for the first time:

- The database directory is created automatically if it does not exist.
- The SQLite database file is generated automatically.
- Required database tables are initialized by the application.
- Complaint records, officer details, and complaint statuses are stored in the database.

## Important

No manual database creation or upload is required.

The database file is excluded from GitHub to prevent uploading local application data.
