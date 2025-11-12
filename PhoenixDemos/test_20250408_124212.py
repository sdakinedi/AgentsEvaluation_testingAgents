import unittest
from selenium import webdriver
from selenium.webdriver.common.keys import Keys

class TestRideBookingFunctionality(unittest.TestCase):
    
    def setUp(self):
        self.driver = webdriver.Chrome()
        self.driver.get("https://example.com")
    
    def test_ride_booking_from_source_a_to_source_b(self):
        source_input = self.driver.find_element_by_id("source")
        source_input.send_keys("Source A")
        
        destination_input = self.driver.find_element_by_id("destination")
        destination_input.send_keys("Source B")
        
        ride_option = self.driver.find_element_by_id("ride_option")
        ride_option.click()
        
        confirm_booking_button = self.driver.find_element_by_id("confirm_booking")
        confirm_booking_button.click()
        
        # Add appropriate assertions here
        self.assertTrue("Booking successful" in self.driver.page_source)
    
    def tearDown(self):
        self.driver.quit()

if __name__ == "__main__":
    unittest.main()