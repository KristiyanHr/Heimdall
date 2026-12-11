import pandas as pd
from hypothesis import strategies as st


@st.composite
def markets(draw: st.DrawFn, max_size: int = 150) -> pd.DataFrame:
    n = draw(st.integers(min_value=1, max_value=max_size))
    lows = draw(st.lists(st.floats(1.0, 1e5), min_size=n, max_size=n))
    ranges = draw(st.lists(st.floats(0.0, 1e4), min_size=n, max_size=n))
    where = draw(st.lists(st.floats(0.0, 1.0), min_size=n, max_size=n))
    high = [lo + r for lo, r in zip(lows, ranges, strict=True)]
    close = [lo + w * r for lo, r, w in zip(lows, ranges, where, strict=True)]
    return pd.DataFrame({"high": high, "low": lows, "close": close})


periods = st.integers(min_value=1, max_value=40)
