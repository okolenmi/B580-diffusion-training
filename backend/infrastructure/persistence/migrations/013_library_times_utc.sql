-- The graph and app libraries wrote naive local time; everything else in the database is UTC with its offset.
UPDATE saved_graphs SET
    created_at = strftime('%Y-%m-%dT%H:%M:%f', created_at, 'utc') || '+00:00',
    updated_at = strftime('%Y-%m-%dT%H:%M:%f', updated_at, 'utc') || '+00:00'
WHERE updated_at NOT LIKE '%+%';
UPDATE apps SET
    created_at = strftime('%Y-%m-%dT%H:%M:%f', created_at, 'utc') || '+00:00',
    updated_at = strftime('%Y-%m-%dT%H:%M:%f', updated_at, 'utc') || '+00:00'
WHERE updated_at NOT LIKE '%+%';
