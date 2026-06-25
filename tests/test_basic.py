from src.data_generator import generate_data

def test():
    df = generate_data(100)
    assert len(df)==100