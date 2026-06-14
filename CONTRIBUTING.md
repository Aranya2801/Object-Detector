# Contributing to Object Detector

## Setup
```bash
git clone https://github.com/your-username/object-detector.git
cd object-detector/backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pre-commit install
```

## Standards
- Black formatter (100 char line length)
- Ruff linting
- Type hints required on all public functions
- Tests required for new features (≥80% coverage)

## Commit Format (Conventional Commits)
```
feat(detection): add Grounding DINO open vocabulary support
fix(tracking): resolve IoU threshold edge case
docs(api): update WebSocket stream documentation
test(zones): add intrusion detection unit tests
```

## PR Checklist
- [ ] Tests added/updated
- [ ] `pytest tests/ -v` passes
- [ ] `ruff check app/` passes  
- [ ] `black --check app/` passes
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
