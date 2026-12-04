.PHONY: install run data test
install:
	pip install -r requirements-dev.txt
data:
	python -m cipher.data
run:
	python -m cipher
test:
	pytest
