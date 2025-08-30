import logging

def test_logging_basic():
    logger = logging.getLogger("test_logger")
    try:
        logger.info("Test log message")
        assert True
    except Exception:
        assert False
