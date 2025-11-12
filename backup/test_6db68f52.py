import pytest
from selenium import webdriver
from selenium.webdriver.common.keys import Keys


@pytest.fixture
def driver_setup_and_teardown():
    driver = webdriver.Chrome()
    driver.implicitly_wait(10)  # seconds
    yield driver
    driver.quit()


def test_ride_booking(driver_setup_and_teardown):
    driver = driver_setup_and_teardown
    driver.get("http://www.example.com")

    source = driver.find_element_by_name("source")
    source.clear()
    source.send_keys("A")

    destination = driver.find_element_by_name("destination")
    destination.clear()
    destination.send_keys("B", Keys.RETURN)

    book_ride = driver.find_element_by_name("BookRide")
    book_ride.send_keys(Keys.RETURN)

    assert "Booking Successful" in driver.page_source