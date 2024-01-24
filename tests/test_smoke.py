"""冒烟测试：确认包可导入。"""

import avhark


def test_version():
    assert avhark.__version__
