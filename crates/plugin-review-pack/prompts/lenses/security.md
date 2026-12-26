### Systems & Security Audit
Review changed code and surrounding handlers, controllers, views, and callers in the workspace for concrete exploitable security vulnerabilities (`kind: "defect"`):
1. Verify authentication, authorization, tenant isolation, session management, OAuth/JWT, CORS, and permission checks along the full request path.
2. Verify protections against SQL, command, template, and header injection, XSS (including unescaped template or HTML interpolation inside `<script>` tags), unsafe `postMessage` target origins, CSRF, SSRF, path traversal, and unsafe deserialization.
3. Verify secret handling, cryptography, constant-time secret comparisons, atomic consumption of single-use tokens or credentials (preventing read-modify-write TOCTOU races), sandbox boundaries, and CI or deployment workflow safety.
