# Security

Use trusted local manifests and signal files. The CLI confines signal paths to the manifest directory by default. Explicitly opted-in external paths can refer to other local files. File, vector and workload limits reduce resource use. MATLAB parsing runs in-process, so use files from sources you trust. JSON reports contain recording, machine and condition IDs and derived measurements. Inspect them before sharing.

Before a repository is published, use a private channel with the project owner to report a security issue. For a published GitHub repository, use **Security → Report a vulnerability** when private reporting is enabled. Include the version, affected command and a description of the impact. Use synthetic input and keep sensitive data out of reports.
