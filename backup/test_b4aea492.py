import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys

class TestRideBooking:
    driver = None

    @pytest.fixture(scope="class", autouse=True)
    def setup(self):
        self.driver = webdriver.Firefox()
        self.driver.implicitly_wait(10)
        yield
        self.driver.quit()

    def test_ride_booking(self):
        # Navigate to web application
        self.driver.get("http://www.webapplication.com")

        # Fill out the ride booking form
        
        # Enter source
        source_field = self.driver.find_element(By.ID, "source_field")
        source_field.clear()
        source_field.send_keys("Source A")
        
        # Enter destination
        destination_field = self.driver.find_element(By.ID, "destination_field")
        destination_field.clear()
        destination_field.send_keys("Destination B")
        
        # Submit the form to book a ride
        submit_button = self.driver.find_element(By.ID, "submit_button")
        submit_button.click()

        # Assert that the booking is successful
        success_message = "Booking Successful"
        assert success_message in self.driver.page_source , "Ride booking was not successful"