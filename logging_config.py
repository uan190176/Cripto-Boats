import logging

def configure_logging(runtime_dir):
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[
                            logging.FileHandler(runtime_dir / 'trading_bot_derivatives.log'),
                            logging.StreamHandler()
                        ])
